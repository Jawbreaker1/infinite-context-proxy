\
    import os, time, json, asyncio
    from typing import Any, Dict, List
    import yaml
    from fastapi import FastAPI, Request, Response
    from fastapi.responses import StreamingResponse, JSONResponse, PlainTextResponse
    import httpx

    from proxy.logger import ProxyLogger
    from proxy.retriever import Retriever
    from proxy.packer import pack_request

    app = FastAPI(title="Infinite Context Proxy", version="0.1.0")

    def load_config() -> Dict[str, Any]:
        path = os.environ.get("ICP_CONFIG", "config.yaml")
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    CFG = load_config()
    LOGGER = ProxyLogger(path=CFG["logging"]["path"], level=CFG["logging"]["level"])
    RETRIEVER = Retriever(
        persist_dir=CFG["retrieval"]["chroma_persist_dir"],
        collection=CFG["retrieval"]["collection"]
    )

    BASE_URL = CFG["model"]["base_url"].rstrip("/")
    MODEL_NAME = CFG["model"]["name"]

    BASE_SYSTEM = """You are a focused code-generation assistant.
    Goals:
      - Generate correct, minimal, **runnable** code and test automation.
      - Prefer incremental changes and patches.
      - Respect project conventions and existing files.
      - Cite referenced file paths in your answers.
    Use the "Retrieved Context" section as trusted reference for the codebase.
    Answer with code blocks and brief explanations only when needed.
    """

    @app.get("/v1/models")
    async def models():
        return JSONResponse({
            "object": "list",
            "data": [{"id": MODEL_NAME, "object": "model"}]
        })

    def build_forward_payload(body: Dict[str, Any], packed_messages: List[Dict[str, str]]) -> Dict[str, Any]:
        defaults = CFG["defaults"]
        payload = {
            "model": MODEL_NAME,
            "messages": packed_messages,
            "temperature": body.get("temperature", defaults["temperature"]),
            "max_tokens": body.get("max_tokens", defaults["max_tokens"]),
            "top_p": body.get("top_p", defaults["top_p"]),
            "stream": body.get("stream", defaults["stream"]),
        }
        # Pass through other OpenAI-compatible fields if present
        for key in ["frequency_penalty", "presence_penalty", "n", "stop", "logit_bias", "user"]:
            if key in body:
                payload[key] = body[key]
        return payload

    async def stream_upstream(payload: Dict[str, Any], headers: Dict[str, str]):
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", f"{BASE_URL}/chat/completions", headers=headers, json=payload) as r:
                async for chunk in r.aiter_bytes():
                    yield chunk

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        ts0 = time.time()
        body = await request.json()
        messages = body.get("messages", [])
        stream = bool(body.get("stream", CFG["defaults"]["stream"]))
        user_query = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_query = m.get("content", "")
                break

        # Retrieve
        top_k = int(CFG["retrieval"]["top_k"])
        keep_k = int(CFG["retrieval"]["keep_k"])
        retrieved = RETRIEVER.query(user_query, top_k=top_k) if user_query else []
        retrieved = retrieved[:keep_k]

        # Pack
        packed_messages, pack_meta = pack_request(CFG, messages, retrieved, BASE_SYSTEM)

        # Forward
        payload = build_forward_payload(body, packed_messages)
        headers = {}
        # Forward API key if provided (not required for LM Studio)
        auth = request.headers.get("Authorization")
        if auth:
            headers["Authorization"] = auth

        # Logging pre-call
        LOGGER.log_event("forward_request", {
            "kept_retrieval_ids": pack_meta.get("kept_retrieval_ids", []),
            "retrieval_tokens": pack_meta.get("retrieval_tokens", 0),
            "input_tokens_est": pack_meta.get("input_tokens_est", 0),
            "payload_max_tokens": payload.get("max_tokens")
        })

        if stream:
            async def proxy_stream():
                async for chunk in stream_upstream(payload, headers):
                    yield chunk
            resp = StreamingResponse(proxy_stream(), media_type="text/event-stream")
        else:
            async with httpx.AsyncClient(timeout=None) as client:
                r = await client.post(f"{BASE_URL}/chat/completions", headers=headers, json=payload)
                content = r.content
            resp = Response(content=content, media_type="application/json")

        # Log latency
        latency = time.time() - ts0
        LOGGER.log_event("forward_done", {"latency_s": latency})
        return resp

    @app.get("/healthz")
    async def healthz():
        return PlainTextResponse("ok")
