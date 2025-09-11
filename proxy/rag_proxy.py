import os, time, json, asyncio, uuid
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

def _normalize_tools_schema(tools: Any):
    """Ensure tools use the nested function schema expected by OpenAI-compatible servers.
    Input may contain flattened entries like {type:'function', name:'...', parameters:{...}}.
    Returns (normalized_tools, changed: bool).
    """
    out = []
    changed = False
    for t in (tools or []):
        if isinstance(t, dict) and t.get("type") == "function":
            if isinstance(t.get("function"), dict):
                out.append(t)  # already nested
            else:
                fn = {}
                for k in ("name", "description", "parameters", "strict"):
                    if k in t:
                        fn[k] = t[k]
                out.append({"type": "function", "function": fn})
                changed = True
        else:
            out.append(t)
    return out, changed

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
            normalized, changed = _normalize_tools_schema(tools)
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
    """Translate upstream Chat Completions SSE to CodexCLI Responses SSE events.

    Emits JSON objects with a required "type" field inside the SSE data:
      - {"type":"response.created","response":{"id":...,"model":...}}
      - {"type":"response.output_text.delta","delta": "..."}
      - {"type":"response.output_item.done","item": { ... }} for function calls or full messages
      - {"type":"response.failed","response": {"error": {...}}}
      - {"type":"response.completed","response": {"id": ...}}
    """
    url = build_upstream_url(endpoint)
    LOGGER.log_event("responses_upstream_connecting", {"endpoint": endpoint, "url": url, "request_id": request_id})
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as r:
                ctype = (r.headers.get("content-type") or "").lower()
                LOGGER.log_event("responses_upstream_connected", {"endpoint": endpoint, "request_id": request_id, "status": r.status_code, "content_type": ctype})

                response_id = request_id
                created_payload = {
                    "type": "response.created",
                    "response": {"id": response_id, "model": payload.get("model") or MODEL_NAME},
                }
                # Emit created AFTER successful connect so we don't fake a working stream
                yield b"event: response.created\n"
                yield f"data: {json.dumps(created_payload)}\n\n".encode("utf-8")

                if r.status_code != 200:
                    text = await r.aread()
                    err_text = text.decode("utf-8", "replace") if isinstance(text, (bytes, bytearray)) else str(text)
                    LOGGER.log_event("responses_upstream_non_200", {"endpoint": endpoint, "request_id": request_id, "status": r.status_code, "body_len": len(err_text)})
                    yield b"event: response.failed\n"
                    fail_payload = {
                        "type": "response.failed",
                        "response": {"error": {"message": err_text, "type": "upstream_error", "status": r.status_code}},
                    }
                    yield f"data: {json.dumps(fail_payload)}\n\n".encode("utf-8")
                    yield b"event: response.completed\n"
                    done_payload = {"type": "response.completed", "response": {"id": response_id}}
                    yield f"data: {json.dumps(done_payload)}\n\n".encode("utf-8")
                    return

                if not ctype.startswith("text/event-stream"):
                    body = await r.aread()
                    try:
                        obj = json.loads(body.decode("utf-8", "replace"))
                    except Exception:
                        obj = {}
                    LOGGER.log_event("responses_upstream_non_sse", {"endpoint": endpoint, "request_id": request_id})
                    choices = obj.get("choices") or []
                    assistant_text = ""
                    if choices:
                        msg = choices[0].get("message") or {}
                        content_full = msg.get("content") or ""
                        if isinstance(content_full, str) and content_full:
                            assistant_text = content_full
                            yield b"event: response.output_text.delta\n"
                            delta_payload = {"type": "response.output_text.delta", "delta": content_full}
                            yield f"data: {json.dumps(delta_payload)}\n\n".encode("utf-8")
                    # Emit a final full message as an output item, then completed
                    if assistant_text:
                        item = {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": assistant_text}],
                        }
                        yield b"event: response.output_item.done\n"
                        yield f"data: {json.dumps({'type': 'response.output_item.done', 'item': item})}\n\n".encode("utf-8")
                    yield b"event: response.completed\n"
                    done_payload = {"type": "response.completed", "response": {"id": response_id}}
                    yield f"data: {json.dumps(done_payload)}\n\n".encode("utf-8")
                    return

                # SSE streaming path
                buf = ""
                first_delta_logged = False
                assistant_agg = []
                emitted_final_item = False
                # tool call aggregation state
                tool_call_state = {"active": False, "name": None, "args": [], "call_id": None}
                try:
                    async for chunk in r.aiter_bytes():
                        try:
                            part = chunk.decode("utf-8", "replace")
                        except Exception:
                            continue
                        buf += part
                        while "\n\n" in buf:
                            block, buf = buf.split("\n\n", 1)
                            data_lines = [line[6:] for line in block.splitlines() if line.startswith("data: ")]
                            for data in data_lines:
                                if data.strip() == "[DONE]":
                                    # If we had a normal assistant message and never emitted a final item, emit it now
                                    if assistant_agg and not tool_call_state["active"] and not emitted_final_item:
                                        item = {
                                            "type": "message",
                                            "role": "assistant",
                                            "content": [{"type": "output_text", "text": "".join(assistant_agg)}],
                                        }
                                        yield b"event: response.output_item.done\n"
                                        yield f"data: {json.dumps({'type': 'response.output_item.done', 'item': item})}\n\n".encode("utf-8")
                                        emitted_final_item = True

                                    yield b"event: response.completed\n"
                                    done_payload = {"type": "response.completed", "response": {"id": response_id}}
                                    yield f"data: {json.dumps(done_payload)}\n\n".encode("utf-8")
                                    return
                                try:
                                    obj = json.loads(data)
                                except Exception:
                                    continue
                                choices = obj.get("choices") or []
                                if choices:
                                    delta = choices[0].get("delta") or {}
                                    # Stream assistant text
                                    text_piece = delta.get("content")
                                    if isinstance(text_piece, str) and text_piece:
                                        assistant_agg.append(text_piece)
                                        if not first_delta_logged:
                                            LOGGER.log_event("responses_first_delta", {"endpoint": endpoint, "request_id": request_id})
                                            first_delta_logged = True
                                        yield b"event: response.output_text.delta\n"
                                        yield f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': text_piece})}\n\n".encode("utf-8")

                                    # Accumulate tool call fragments if present
                                    tcs = delta.get("tool_calls")
                                    if isinstance(tcs, list) and tcs:
                                        tool_call_state["active"] = True
                                        tc0 = tcs[0] or {}
                                        if tool_call_state["call_id"] is None:
                                            tc_id = tc0.get("id")
                                            if isinstance(tc_id, str) and tc_id:
                                                tool_call_state["call_id"] = tc_id
                                        fn = tc0.get("function") or {}
                                        name = fn.get("name")
                                        if isinstance(name, str) and name:
                                            tool_call_state["name"] = name
                                        args_fragment = fn.get("arguments")
                                        if isinstance(args_fragment, str) and args_fragment:
                                            tool_call_state["args"].append(args_fragment)

                                    # On finish, emit a final item depending on the reason
                                    finish = choices[0].get("finish_reason")
                                    if isinstance(finish, str) and finish:
                                        if finish == "tool_calls" and tool_call_state["active"]:
                                            item = {
                                                "type": "function_call",
                                                "name": tool_call_state["name"] or "",
                                                "arguments": "".join(tool_call_state["args"]),
                                                "call_id": tool_call_state["call_id"] or "",
                                            }
                                            yield b"event: response.output_item.done\n"
                                            yield f"data: {json.dumps({'type': 'response.output_item.done', 'item': item})}\n\n".encode("utf-8")
                                            emitted_final_item = True
                                        elif finish == "stop":
                                            if assistant_agg and not emitted_final_item:
                                                item = {
                                                    "type": "message",
                                                    "role": "assistant",
                                                    "content": [{"type": "output_text", "text": "".join(assistant_agg)}],
                                                }
                                                yield b"event: response.output_item.done\n"
                                                yield f"data: {json.dumps({'type': 'response.output_item.done', 'item': item})}\n\n".encode("utf-8")
                                                emitted_final_item = True
                except asyncio.CancelledError:
                    LOGGER.log_event("responses_client_cancelled", {"endpoint": endpoint, "request_id": request_id})
                    return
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

def messages_from_responses_body(body: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Map OpenAI Responses-style bodies into chat-completions messages.
    Supports:
      - {"messages": [...]} (already chat-shaped)
      - {"input": "..."} (simple string)
      - {"input": [{"role":"user","content":[{type,text}...]} , ...]}
      - {"input": [{"type":"input_text","text":"..."}, ...]} (no role → assume user)
      - {"input": [{"type":"function_call_output","call_id":"...","output":{...}}]}
        → maps to a Chat Completions tool message with tool_call_id
    """
    msgs = body.get("messages")
    if isinstance(msgs, list) and msgs:
        return msgs

    inp = body.get("input")

    # Case 1: plain string
    if isinstance(inp, str) and inp.strip():
        return [{"role": "user", "content": inp}]

    # Helper to normalize content parts → single text
    def parts_to_text(parts: Any) -> str:
        if isinstance(parts, list):
            texts = []
            for p in parts:
                if isinstance(p, dict):
                    # Prefer common keys for text-like parts
                    t = p.get("text") or p.get("input_text") or p.get("content")
                    if isinstance(t, str) and t.strip():
                        texts.append(t)
            return "\n".join(texts)
        if isinstance(parts, str):
            return parts
        return ""

    out: List[Dict[str, Any]] = []

    # Case 2: list input – could be a list of messages or parts
    if isinstance(inp, list):
        # Two shapes possible: a list of message-like dicts with roles, or a list of
        # ResponseInputItem objects tagged by "type" (Responses API), or a flat list of parts.
        looks_like_messages = any(isinstance(it, dict) and it.get("role") for it in inp)
        looks_like_tagged = any(isinstance(it, dict) and it.get("type") for it in inp)
        if looks_like_messages and not looks_like_tagged:
            for m in inp:
                if not isinstance(m, dict):
                    continue
                role = m.get("role") or "user"
                content = m.get("content")
                text = parts_to_text(content)
                out.append({"role": role, "content": text})
        elif looks_like_tagged:
            for it in inp:
                if not isinstance(it, dict):
                    continue
                ty = (it.get("type") or "").lower()
                if ty == "message":
                    role = it.get("role") or "user"
                    content = it.get("content")
                    text = parts_to_text(content)
                    out.append({"role": role, "content": text})
                elif ty in ("function_call_output", "custom_tool_call_output", "mcp_tool_call_output"):
                    call_id = it.get("call_id") or it.get("id") or ""
                    output = it.get("output")
                    # Some schemas wrap output as {success, content}
                    if isinstance(output, dict):
                        tool_text = output.get("content") or ""
                    else:
                        tool_text = output or ""
                    if not isinstance(tool_text, str):
                        tool_text = str(tool_text)
                    msg = {"role": "tool", "content": tool_text}
                    if call_id:
                        msg["tool_call_id"] = call_id
                    out.append(msg)
                else:
                    # Unknown item; ignore
                    pass
        else:
            # Treat as a list of content parts for a single user turn
            text = parts_to_text(inp)
            if text:
                out.append({"role": "user", "content": text})

    return out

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
