import os, time, json, asyncio, uuid
from typing import Any, Dict, List
import yaml
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse, JSONResponse, PlainTextResponse
import httpx

from proxy.logger import ProxyLogger
from proxy.retriever import Retriever
from proxy.packer import pack_request
from proxy.protocol.tools_compat import normalize_tools_schema
from proxy.protocol.responses_input_mapper import messages_from_responses_body
from proxy.services.upstream_client import UpstreamClient
from proxy.stream.chat_to_responses import translate_httpx_stream_to_responses

app = FastAPI(title="Infinite Context Proxy", version="0.1.0")

def load_config() -> Dict[str, Any]:
    path = os.environ.get("ICP_CONFIG", "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

CFG = load_config()
LOGGER = ProxyLogger(path=CFG["logging"]["path"], level=CFG["logging"]["level"])
RETRIEVER = Retriever(
    persist_dir=CFG["retrieval"]["chroma_persist_dir"],
    collection=CFG["retrieval"]["collection"],
    embed_model=CFG["retrieval"].get("embedding_model"),
    device=CFG["retrieval"].get("device", "auto"),
    min_relevance=float(CFG["retrieval"].get("min_relevance", 0.0)),
    per_file_limit=CFG["retrieval"].get("per_file_limit"),
)

# Timeouts (configurable)
_timeouts = CFG.get("timeouts", {})
TIMEOUT = httpx.Timeout(
    connect=float(_timeouts.get("connect", 5.0)),
    read=float(_timeouts.get("read", 600.0)),
    write=float(_timeouts.get("write", 30.0)),
    pool=float(_timeouts.get("pool", 5.0)),
)

BASE_URL = CFG["model"]["base_url"].rstrip("/")
MODEL_NAME = CFG["model"]["name"]
UPSTREAM = UpstreamClient(BASE_URL, TIMEOUT)

# Ensure we hit the correct upstream path whether BASE_URL includes /v1 or not
def _normalize_endpoint(ep: str) -> str:
    if not ep.startswith("/"):
        ep = "/" + ep
    return ep

def build_upstream_url(endpoint: str) -> str:
    ep = _normalize_endpoint(endpoint)
    base = BASE_URL.rstrip("/")
    # If base already ends with /v1, do not add another /v1
    if base.endswith("/v1"):
        return f"{base}{ep}"
    # Otherwise, ensure /v1 is present once
    if ep.startswith("/v1/"):
        return f"{base}{ep}"
    return f"{base}/v1{ep}"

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

def extract_user_query(messages: List[Dict[str, Any]]) -> str:
    """Return last user text content; supports content as list-of-parts."""
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content", "")
            if isinstance(c, list):
                parts = [p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"]
                return " ".join([p for p in parts if p])
            return str(c or "")
    return ""

def tools_active(messages: List[Dict[str, Any]]) -> bool:
    """True if the tail of history includes assistant.tool_calls or tool messages before the last user."""
    for m in reversed(messages):
        role = m.get("role")
        if role == "user":
            break
        if (role == "assistant" and m.get("tool_calls")) or role == "tool":
            return True
    return False

# (tools normalization moved to proxy.protocol.tools_compat)

def build_forward_payload(body: Dict[str, Any], packed_messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build the upstream payload and pass through tool/function fields.
    This ensures CodexCLI tool-calls work end-to-end through the proxy.
    """
    defaults = CFG["defaults"]
    payload: Dict[str, Any] = {
        "model": MODEL_NAME,
        "messages": packed_messages,
        "temperature": body.get("temperature", defaults["temperature"]),
        "max_tokens": body.get("max_tokens", defaults["max_tokens"]),
        "top_p": body.get("top_p", defaults["top_p"]),
        "stream": body.get("stream", defaults["stream"]),
    }

    # Pass through keys CodexCLI / OpenAI clients rely on for tool-calling and extras
    passthrough_keys = [
        # Tool calling (modern)
        "tools", "tool_choice", "parallel_tool_calls",
        # Legacy function calling
        "functions", "function_call",
        # Other useful OpenAI fields
        "response_format", "metadata",
        "stop", "frequency_penalty", "presence_penalty", "n", "logit_bias", "user",
        # Safe to pass if present (multimodal / advanced)
        "modalities", "audio", "vision", "reasoning",
    ]
    for key in passthrough_keys:
        if key in body:
            payload[key] = body[key]

    # Compatibility shim: normalize tool schema for LM Studio / OpenAI chat-completions
    try:
        tools = payload.get("tools")
        funcs = payload.get("functions")

        if tools:
            normalized, changed = normalize_tools_schema(tools)
            payload["tools"] = normalized
            if changed:
                LOGGER.log_event("compat_tools_normalized", {"count": len(normalized)})
        elif funcs:
            # Legacy 'functions' → 'tools'
            payload["tools"] = [{"type": "function", "function": f} for f in funcs if isinstance(f, dict)]
            payload.pop("functions", None)
            LOGGER.log_event("compat_functions_upconverted", {"count": len(payload["tools"])})
    except Exception as e:
        # Do not block the request on normalization errors
        LOGGER.log_event("compat_tools_normalize_error", {"error": str(e)})

    return payload

async def stream_upstream(endpoint: str, payload: Dict[str, Any], headers: Dict[str, str]):
    url = build_upstream_url(endpoint)
    LOGGER.log_event("upstream_connecting", {"endpoint": endpoint, "url": url})
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as r:
            ctype = (r.headers.get("content-type") or "").lower()
            LOGGER.log_event("upstream_connected", {"endpoint": endpoint, "status": r.status_code, "content_type": ctype})
            if r.status_code != 200:
                text = await r.aread()
                err_text = text.decode("utf-8", "replace") if isinstance(text, (bytes, bytearray)) else str(text)
                LOGGER.log_event("upstream_non_200", {"endpoint": endpoint, "status": r.status_code, "body_len": len(err_text)})
                yield f"data: {json.dumps({'error': {'message': err_text, 'type': 'upstream_error', 'status': r.status_code}})}\n\n".encode("utf-8")
                return
            try:
                async for chunk in r.aiter_bytes():
                    yield chunk
            except asyncio.CancelledError:
                LOGGER.log_event("client_cancelled_stream", {"endpoint": endpoint})
                return

async def stream_chat_as_responses(endpoint: str, payload: Dict[str, Any], headers: Dict[str, str], request_id: str):
    url = UPSTREAM.build_url(endpoint)
    LOGGER.log_event("responses_upstream_connecting", {"endpoint": endpoint, "url": url, "request_id": request_id})
    try:
        async with UPSTREAM.stream_post(endpoint, headers=headers, json=payload) as r:
            async for out in translate_httpx_stream_to_responses(
                r,
                response_id=request_id,
                model=payload.get("model") or MODEL_NAME,
                logger=LOGGER,
                endpoint=endpoint,
            ):
                yield out
    except Exception as e:
        LOGGER.log_event("responses_upstream_connect_error", {"endpoint": endpoint, "request_id": request_id, "error": f"{type(e).__name__}: {e}"})
        yield b"event: response.failed\n"
        yield f"data: {json.dumps({'type':'response.failed','response': {'error': {'message': str(e), 'type': 'upstream_connect_error'}}})}\n\n".encode("utf-8")
        yield b"event: response.completed\n"
        yield f"data: {json.dumps({'type':'response.completed','response': {'id': request_id}})}\n\n".encode("utf-8")
        return

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    ts0 = time.time()
    body = await request.json()
    messages = body.get("messages", [])
    stream = bool(body.get("stream", CFG["defaults"]["stream"]))

    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    user_query = extract_user_query(messages)

    # Retrieve (optionally skip when tool handshakes are active)
    top_k = int(CFG["retrieval"]["top_k"])
    keep_k = int(CFG["retrieval"]["keep_k"])
    skip_when_tools = bool(CFG.get("packing", {}).get("skip_when_tools_present", False))
    do_retrieval = bool(user_query) and not (skip_when_tools and tools_active(messages))
    retrieved = []
    if do_retrieval:
        retrieved = RETRIEVER.query(
            user_query,
            top_k=top_k,
            min_score=CFG["retrieval"].get("min_relevance"),
            per_file_limit=CFG["retrieval"].get("per_file_limit"),
        )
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
    for h in ("OpenAI-Organization", "OpenAI-Project"):
        if h in request.headers:
            headers[h] = request.headers[h]

    # Logging pre-call
    LOGGER.log_event("forward_request", {
        "request_id": request_id,
        "model": payload.get("model"),
        "stream": bool(payload.get("stream")),
        "kept_retrieval_ids": pack_meta.get("kept_retrieval_ids", []),
        "retrieval_tokens": pack_meta.get("retrieval_tokens", 0),
        "input_tokens_est": pack_meta.get("input_tokens_est", 0),
        "payload_max_tokens": payload.get("max_tokens"),
        "skipped_retrieval_due_to_tools": bool(user_query) and not do_retrieval,
    })

    if stream:
        async def proxy_stream():
            async for chunk in stream_upstream("/chat/completions", payload, headers):
                yield chunk
        resp = StreamingResponse(
            proxy_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Request-Id": request_id,
            },
        )
    else:
        try:
            url = build_upstream_url("/chat/completions")
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                r = await client.post(url, headers=headers, json=payload)
                content_type = r.headers.get("content-type", "application/json")
                resp = Response(content=r.content, media_type=content_type, status_code=r.status_code)
        except Exception as e:
            err = {"error": {"message": f"Upstream request failed: {e}", "type": "proxy_error"}}
            resp = JSONResponse(err, status_code=502)
        resp.headers["X-Request-Id"] = request_id

    # Log latency
    latency = time.time() - ts0
    LOGGER.log_event("forward_done", {"request_id": request_id, "latency_s": latency})
    return resp

""" Responses input mapping moved to proxy.protocol.responses_input_mapper """

@app.post("/v1/responses")
async def responses(request: Request):
    ts0 = time.time()
    body = await request.json()

    # Build messages from Responses body (supports "input" or "messages")
    msgs_in = messages_from_responses_body(body)

    # Allow inline instructions as an extra system preface if provided
    instructions = body.get("instructions")
    base_system = BASE_SYSTEM + ("\n\n" + str(instructions) if isinstance(instructions, str) and instructions.strip() else "")

    stream = bool(body.get("stream", CFG["defaults"]["stream"]))
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex

    user_query = extract_user_query(msgs_in)

    # Retrieval (reuse same policy)
    top_k = int(CFG["retrieval"]["top_k"])
    keep_k = int(CFG["retrieval"]["keep_k"])
    skip_when_tools = bool(CFG.get("packing", {}).get("skip_when_tools_present", False))
    do_retrieval = bool(user_query) and not (skip_when_tools and tools_active(msgs_in))
    retrieved = []
    if do_retrieval:
        retrieved = RETRIEVER.query(
            user_query,
            top_k=top_k,
            min_score=CFG["retrieval"].get("min_relevance"),
            per_file_limit=CFG["retrieval"].get("per_file_limit"),
        )
        retrieved = retrieved[:keep_k]
    LOGGER.log_event("responses_pack", {
        "request_id": request_id,
        "messages_len": len(msgs_in),
        "do_retrieval": do_retrieval,
        "retrieved_len": len(retrieved),
    })

    # Pack with potential extra system instructions
    packed_messages, pack_meta = pack_request(CFG, msgs_in, retrieved, base_system)

    # Build a chat-compatible upstream payload
    payload = build_forward_payload(body, packed_messages)

    # Headers
    headers = {}
    auth = request.headers.get("Authorization")
    if auth:
        headers["Authorization"] = auth
    for h in ("OpenAI-Organization", "OpenAI-Project"):
        if h in request.headers:
            headers[h] = request.headers[h]

    # Log
    LOGGER.log_event("forward_request", {
        "request_id": request_id,
        "model": payload.get("model"),
        "stream": bool(payload.get("stream")),
        "kept_retrieval_ids": pack_meta.get("kept_retrieval_ids", []),
        "retrieval_tokens": pack_meta.get("retrieval_tokens", 0),
        "input_tokens_est": pack_meta.get("input_tokens_est", 0),
        "payload_max_tokens": payload.get("max_tokens"),
        "skipped_retrieval_due_to_tools": bool(user_query) and not do_retrieval,
        "api_surface": "responses",
    })

    # For compatibility with LM Studio (which may not support /responses),
    # we forward to /chat/completions but keep the SSE content as-is.
    if stream:
        async def proxy_stream():
            async for chunk in stream_chat_as_responses("/chat/completions", payload, headers, request_id):
                yield chunk
        resp = StreamingResponse(
            proxy_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Request-Id": request_id,
            },
        )
        # Optional: keep-alive ping interval for strict clients (FastAPI/uvicorn handles TCP keepalive; SSE ping helps app-level timeouts)
        # Note: If you want pings, uncomment below and implement a wrapper generator that yields ': ping\n\n' every N seconds between chunks.
        # resp.headers["X-Accel-Buffering"] = "no"
    else:
        try:
            url = build_upstream_url("/chat/completions")
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                r = await client.post(url, headers=headers, json=payload)
                content_type = r.headers.get("content-type", "application/json")
                resp = Response(content=r.content, media_type=content_type, status_code=r.status_code)
        except Exception as e:
            err = {"error": {"message": f"Upstream request failed: {e}", "type": "proxy_error"}}
            resp = JSONResponse(err, status_code=502)
        resp.headers["X-Request-Id"] = request_id

    latency = time.time() - ts0
    LOGGER.log_event("forward_done", {"request_id": request_id, "latency_s": latency})
    return resp

@app.get("/healthz")
async def healthz():
    return PlainTextResponse("ok")

# Debug endpoints (enable by setting ICP_DEBUG=1)
if os.environ.get("ICP_DEBUG"):
    @app.get("/debug/collections")
    async def debug_collections():
        try:
            cols = RETRIEVER.client.list_collections()  # type: ignore[attr-defined]
            names = [getattr(c, "name", None) or getattr(c, "_name", None) or str(c) for c in (cols or [])]
            return JSONResponse({"collections": names})
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/debug/retrieval")
    async def debug_retrieval(q: str, k: int | None = None, min_relevance: float | None = None):
        try:
            top_k = int(k or CFG["retrieval"]["top_k"])  # type: ignore[index]
            items = RETRIEVER.query(
                q,
                top_k=top_k,
                min_score=min_relevance if min_relevance is not None else CFG["retrieval"].get("min_relevance"),
                per_file_limit=CFG["retrieval"].get("per_file_limit"),
            )
            # Only return safe fields
            out = [
                {
                    "id": it.get("id"),
                    "score": it.get("score"),
                    "file_path": it.get("file_path"),
                    "start_line": it.get("start_line"),
                    "end_line": it.get("end_line"),
                    "preview": (it.get("text") or "").splitlines()[:8],
                }
                for it in items
            ]
            return JSONResponse({"results": out})
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/debug/chunk")
    async def debug_chunk(id: str):  # noqa: A002 - fastapi param name
        try:
            col = RETRIEVER.collection
            res = col.get(ids=[id], include=["documents", "metadatas", "embeddings", "uris"])  # type: ignore[attr-defined]
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            ids = res.get("ids") or []
            if not docs:
                return JSONResponse({"ok": False, "message": "not found"}, status_code=404)
            return JSONResponse({
                "id": ids[0] if ids else id,
                "metadata": metas[0] if metas else {},
                "text": docs[0],
            })
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)
