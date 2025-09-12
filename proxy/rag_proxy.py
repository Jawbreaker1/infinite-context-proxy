import os, time, json, asyncio, uuid
from typing import Any, Dict, List
import yaml
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse, JSONResponse, PlainTextResponse
import httpx
import re

from proxy.logger import ProxyLogger
from proxy.retriever import Retriever
from proxy.packer import pack_request
from proxy.protocol.tools_compat import normalize_tools_schema
from proxy.protocol.responses_input_mapper import messages_from_responses_body
from proxy.services.upstream_client import UpstreamClient
from proxy.stream.chat_to_responses import translate_httpx_stream_to_responses
try:
    from proxy.artifacts import ArtifactStore, Embedder
except Exception:  # pragma: no cover
    ArtifactStore = None  # type: ignore
    Embedder = None  # type: ignore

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

# Optional ingest/notes config (Phase 2 features). Tests enable via monkeypatch.
INGEST_CFG: Dict[str, Any] = dict(CFG.get("ingest", {})) if isinstance(CFG.get("ingest"), dict) else {}
NOTES_CFG: Dict[str, Any] = dict(CFG.get("notes", {})) if isinstance(CFG.get("notes"), dict) else {}
SUMMARY_CFG: Dict[str, Any] = dict(CFG.get("summary", {})) if isinstance(CFG.get("summary"), dict) else {}
# In-memory per-session counters for cadence control
SUMMARY_STATE: Dict[str, Dict[str, int]] = {}

# Placeholders that tests can monkeypatch with stubs; real wiring optional in Phase 1
ARTIFACTS_STORE = None  # expected to have: add_artifacts(items), add_notes(items), list_notes, delete_note_by_id, delete_notes_by_session
ARTIFACTS_RETRIEVER = None  # optional secondary retriever for artifacts weighting (unused in Phase 1)

# Initialize a default artifacts store (wired to Chroma) if possible
try:  # pragma: no cover - environment dependent
    if ArtifactStore is not None and Embedder is not None:
        persist_dir = CFG["retrieval"]["chroma_persist_dir"]
        # configurable collection name with sensible default
        artifacts_coll = (INGEST_CFG.get("artifacts_collection") if isinstance(INGEST_CFG, dict) else None) or "assistant_artifacts"
        embed_model = CFG["retrieval"].get("embedding_model") or "intfloat/e5-base-v2"
        _embedder = Embedder(embed_model)
        ARTIFACTS_STORE = ArtifactStore(persist_dir=persist_dir, collection=artifacts_coll, embedder=_embedder)
except Exception:
    ARTIFACTS_STORE = None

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


def is_low_intent_greeting(text: str) -> bool:
    if not isinstance(text, str):
        return False
    s = text.strip().lower()
    if not s:
        return False
    # Short, low-intent greetings/acks to avoid unintended tool use and retrieval
    GREET_PAT = re.compile(r"^(hi|hello|hey|yo|thanks|thank you|ok|okay|hola|hej|hallå)[!.?]*$")
    if len(s) <= 24 and GREET_PAT.match(s):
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

# ----------------------
# Ingest helpers (optional)
# ----------------------

_FILE_FENCE_RE = re.compile(r"```file:([^\n`]+)\n(.*?)\n```", re.DOTALL)


def _parse_file_artifacts(text: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not isinstance(text, str) or not text:
        return items
    for m in _FILE_FENCE_RE.finditer(text):
        file_path = (m.group(1) or "").strip()
        body = m.group(2) or ""
        if file_path and body:
            items.append({"file_path": file_path, "text": body})
    return items


def _auto_extract_notes(text: str, session_id: str | None = None) -> List[Dict[str, Any]]:
    if not isinstance(text, str) or not text:
        return []
    cfg = NOTES_CFG or {}
    if not bool(cfg.get("auto_capture")):
        return []
    min_chars = int(cfg.get("min_chars", 0) or 0)
    pinned_threshold = int(cfg.get("pinned_threshold", 2) or 2)

    lines = [ln.strip() for ln in text.splitlines()]
    interesting: List[str] = []
    for ln in lines:
        lnl = ln.lower()
        if (
            lnl.startswith("decision:")
            or lnl.startswith("- decision:")
            or lnl.startswith("next steps:")
            or lnl.startswith("- next:")
            or lnl.startswith("insight:")
            or lnl.startswith("- insight:")
            or lnl.startswith("hint:")
            or lnl.startswith("- hint:")
        ):
            if len(ln) >= max(1, min_chars):
                interesting.append(ln)

    if not interesting:
        return []

    note_text = "\n".join(interesting)
    note = {
        "content": note_text,
        "title": "Insights/Decisions",
        "pinned": len(interesting) >= pinned_threshold,
    }
    if session_id:
        note["session_id"] = session_id
    return [note]


def _maybe_ingest(text: str, session_id: str | None = None):
    """If ingest is enabled and a store is present, persist artifacts and notes."""
    try:
        if not isinstance(text, str) or not text:
            return
        if not isinstance(INGEST_CFG, dict):
            return
        store = globals().get("ARTIFACTS_STORE")
        if store is None:
            return

        if bool(INGEST_CFG.get("enable_chat_artifacts")):
            arts = _parse_file_artifacts(text)
            if arts:
                for it in arts:
                    if session_id:
                        it["session_id"] = session_id
                try:
                    store.add_artifacts(arts)
                    try:
                        LOGGER.log_event("ingest_artifacts_added", {"count": len(arts), "session_id": session_id, "files": [a.get("file_path") for a in arts]})
                    except Exception:
                        pass
                except Exception:
                    pass

        # Auto notes (decisions/insights)
        notes = _auto_extract_notes(text, session_id=session_id)
        if notes:
            try:
                store.add_notes(notes)
                try:
                    LOGGER.log_event("ingest_notes_added", {"count": len(notes), "session_id": session_id})
                except Exception:
                    pass
            except Exception:
                pass
    except Exception:
        # Never crash the request due to ingest
        pass


async def _maybe_summarize(last_assistant_text: str, session_id: str | None, headers: Dict[str, str]):
    """Optionally call the model to produce a rolling summary and persist it as a pinned note.
    This is a best-effort, non-blocking helper: failures are logged but do not error the main turn.
    """
    try:
        if not isinstance(SUMMARY_CFG, dict) or not bool(SUMMARY_CFG.get("enable")):
            return
        if not last_assistant_text or not session_id:
            return
        store = globals().get("ARTIFACTS_STORE")
        if store is None or not hasattr(store, "add_notes"):
            return

        # Cadence gating per session
        trig = int(SUMMARY_CFG.get("trigger_turns", 7) or 7)
        cadence = int(SUMMARY_CFG.get("update_cadence_turns", 7) or 7)
        st = SUMMARY_STATE.get(session_id) or {"turns": 0, "last": 0}
        st["turns"] = int(st.get("turns", 0)) + 1
        SUMMARY_STATE[session_id] = st
        if st["turns"] < trig:
            return
        if (st["turns"] - int(st.get("last", 0))) < cadence:
            return

        # Build a concise summarizer prompt; include a marker word 'summarizer' for test fixtures
        sys = (
            "You are a summarizer. Summarizer task: Extract key Decisions and Next steps as short bullets.\n"
            "Respond with lines starting with 'Decision:' or 'Next steps:' only."
        )
        # Respect max tokens from config
        max_tok = int(SUMMARY_CFG.get("summary_max_tokens", 128) or 128)

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": last_assistant_text},
            ],
            "temperature": 0.0,
            "max_tokens": max_tok,
            "stream": False,
        }
        url = build_upstream_url("/chat/completions")
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            r = await client.post(url, headers=headers, json=payload)
            try:
                status = getattr(r, "status_code", 200)
                if status != 200:
                    return
                body = json.loads(r.content.decode("utf-8", "replace"))
                choices = body.get("choices") or []
                if not choices:
                    return
                msg = choices[0].get("message") or {}
                content_full = msg.get("content") or ""
                if not isinstance(content_full, str) or not content_full.strip():
                    return
            except Exception:
                return

        # Persist as a pinned note
        try:
            store.add_notes([
                {
                    "content": content_full,
                    "title": "Rolling Summary",
                    "pinned": True,
                    "session_id": session_id,
                }
            ])
            # Mark last summary turn regardless of store outcome
            st["last"] = st["turns"]
            try:
                LOGGER.log_event("summary_created", {"session_id": session_id})
            except Exception:
                pass
        except Exception:
            pass
    except Exception:
        pass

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
    # Gate retrieval on conversation/tool state and avoid RAG for low-intent greetings
    do_retrieval = (
        bool(user_query)
        and not (skip_when_tools and tools_active(messages))
        and not is_low_intent_greeting(user_query)
    )
    retrieved = []
    if do_retrieval:
        retrieved = RETRIEVER.query(
            user_query,
            top_k=top_k,
            min_score=CFG["retrieval"].get("min_relevance"),
            per_file_limit=CFG["retrieval"].get("per_file_limit"),
        )
        retrieved = retrieved[:keep_k]

    # Gather pinned notes (per session) if available
    pinned_notes = []
    try:
        sess_id = request.headers.get("X-Session-Id") or request.headers.get("x-session-id")
        if sess_id and ARTIFACTS_STORE and hasattr(ARTIFACTS_STORE, "list_notes"):
            pinned_notes = ARTIFACTS_STORE.list_notes(session_id=sess_id, pinned=True, limit=20)  # type: ignore[assignment]
    except Exception:
        pinned_notes = []

    # Pack
    packed_messages, pack_meta = pack_request(CFG, messages, retrieved, BASE_SYSTEM, pinned_notes=pinned_notes)

    # Forward
    payload = build_forward_payload(body, packed_messages)
    # Heuristic: suppress tool use on simple greetings unless the client explicitly set tool_choice
    if "tool_choice" not in body and is_low_intent_greeting(user_query):
        payload["tool_choice"] = "none"
        LOGGER.log_event("policy_tool_choice_none_greeting", {"request_id": request_id})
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
        # When enabled, capture assistant deltas to persist artifacts/notes after stream completes
        capture_streaming = bool(INGEST_CFG.get("capture_streaming")) if isinstance(INGEST_CFG, dict) else False

        async def proxy_stream():
            aggregated_text: List[str] = []

            async def _gen():
                url = build_upstream_url("/chat/completions")
                LOGGER.log_event("upstream_connecting", {"endpoint": "/chat/completions", "url": url})
                async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                    async with client.stream("POST", url, headers=headers, json=payload) as r:
                        # Be robust to test doubles that lack headers/status
                        headers_obj = getattr(r, "headers", {}) or {}
                        try:
                            ctype = (headers_obj.get("content-type") or "").lower()
                        except Exception:
                            ctype = ""
                        status = getattr(r, "status_code", 200)
                        LOGGER.log_event("upstream_connected", {"endpoint": "/chat/completions", "status": status, "content_type": ctype})
                        if status != 200:
                            text = await r.aread()
                            err_text = text.decode("utf-8", "replace") if isinstance(text, (bytes, bytearray)) else str(text)
                            yield f"data: {json.dumps({'error': {'message': err_text, 'type': 'upstream_error', 'status': status}})}\n\n".encode("utf-8")
                            return
                        buf = ""
                        try:
                            async for chunk in r.aiter_bytes():
                                # Forward the chunk to the client
                                yield chunk
                                # Optionally capture assistant text deltas from SSE for ingest
                                if capture_streaming:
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
                                                continue
                                            try:
                                                obj = json.loads(data)
                                            except Exception:
                                                continue
                                            choices = obj.get("choices") or []
                                            if not choices:
                                                continue
                                            delta = choices[0].get("delta") or {}
                                            text_piece = delta.get("content")
                                            if isinstance(text_piece, str) and text_piece:
                                                aggregated_text.append(text_piece)
                        except asyncio.CancelledError:
                            return

            # Yield while capturing
            async for c in _gen():
                yield c

            # Stream finished – run ingest if configured
            if capture_streaming and aggregated_text:
                session_id = request.headers.get("X-Session-Id") or request.headers.get("x-session-id")
                full_text = "".join(aggregated_text)
                _maybe_ingest(full_text, session_id=session_id)
                # Optionally trigger rolling summary on streamed text
                await _maybe_summarize(full_text, session_id=session_id, headers=headers)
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
                # Be robust to test doubles that lack headers/status
                headers_obj = getattr(r, "headers", {}) or {}
                try:
                    content_type = headers_obj.get("content-type", "application/json")
                except Exception:
                    content_type = "application/json"
                # Ingest artifacts/notes from non-streaming assistant output if enabled
                try:
                    status = getattr(r, "status_code", 200)
                    if status == 200 and bool(INGEST_CFG.get("enable_chat_artifacts")):
                        body = json.loads(r.content.decode("utf-8", "replace"))
                        choices = body.get("choices") or []
                        if choices:
                            msg = choices[0].get("message") or {}
                            content_full = msg.get("content") or ""
                            if isinstance(content_full, str) and content_full:
                                session_id = request.headers.get("X-Session-Id") or request.headers.get("x-session-id")
                                _maybe_ingest(content_full, session_id=session_id)
                                # Optionally trigger rolling summary after ingest
                                await _maybe_summarize(content_full, session_id=session_id, headers=headers)
                except Exception:
                    pass
                resp = Response(content=r.content, media_type=content_type, status_code=getattr(r, "status_code", 200))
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
    do_retrieval = (
        bool(user_query)
        and not (skip_when_tools and tools_active(msgs_in))
        and not is_low_intent_greeting(user_query)
    )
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

    # Pinned notes by session (if available)
    pinned_notes = []
    try:
        sess_id = request.headers.get("X-Session-Id") or request.headers.get("x-session-id")
        if sess_id and ARTIFACTS_STORE and hasattr(ARTIFACTS_STORE, "list_notes"):
            pinned_notes = ARTIFACTS_STORE.list_notes(session_id=sess_id, pinned=True, limit=20)  # type: ignore[assignment]
    except Exception:
        pinned_notes = []

    # Pack with potential extra system instructions and pinned notes
    packed_messages, pack_meta = pack_request(CFG, msgs_in, retrieved, base_system, pinned_notes=pinned_notes)

    # Build a chat-compatible upstream payload
    payload = build_forward_payload(body, packed_messages)
    if "tool_choice" not in body and is_low_intent_greeting(user_query):
        payload["tool_choice"] = "none"
        LOGGER.log_event("policy_tool_choice_none_greeting", {"request_id": request_id})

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

# ----------------------
# Notes CRUD (optional store)
# ----------------------

@app.post("/notes")
async def create_note(body: Dict[str, Any]):
    store = globals().get("ARTIFACTS_STORE")
    if store is None:
        return JSONResponse({"ok": False, "error": "store_unavailable"}, status_code=400)
    try:
        ids = store.add_notes([body])  # tests pass a single note body
        try:
            LOGGER.log_event("note_created", {"count": len(ids) if ids else 1})
        except Exception:
            pass
        return JSONResponse({"ok": True, "ids": ids if ids is not None else []})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/notes")
async def list_notes(session: str | None = None, pinned: bool | None = None, limit: int | None = None):
    store = globals().get("ARTIFACTS_STORE")
    if store is None:
        return JSONResponse({"notes": []})
    try:
        notes = store.list_notes(session_id=session, pinned=pinned, limit=limit)
        try:
            LOGGER.log_event("notes_listed", {"count": len(notes), "session_id": session, "pinned": pinned})
        except Exception:
            pass
        return JSONResponse({"notes": notes})
    except Exception as e:
        return JSONResponse({"notes": [], "error": str(e)}, status_code=500)


@app.delete("/notes/{note_id}")
async def delete_note(note_id: str):
    store = globals().get("ARTIFACTS_STORE")
    if store is None:
        return JSONResponse({"ok": False, "error": "store_unavailable"}, status_code=400)
    try:
        store.delete_note_by_id(note_id)
        try:
            LOGGER.log_event("note_deleted", {"note_id": note_id})
        except Exception:
            pass
        return JSONResponse({"ok": True})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.delete("/notes")
async def delete_notes_by_session(session: str):
    store = globals().get("ARTIFACTS_STORE")
    if store is None:
        return JSONResponse({"ok": False, "error": "store_unavailable"}, status_code=400)
    try:
        store.delete_notes_by_session(session)
        try:
            LOGGER.log_event("notes_deleted_by_session", {"session_id": session})
        except Exception:
            pass
        return JSONResponse({"ok": True})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

# Extra debug endpoints when ICP_DEBUG=1
if os.environ.get("ICP_DEBUG"):
    @app.get("/debug/notes")
    async def debug_notes(session: str | None = None, pinned: bool | None = None, limit: int | None = 50):
        store = globals().get("ARTIFACTS_STORE")
        if store is None:
            return JSONResponse({"notes": []})
        try:
            notes = store.list_notes(session_id=session, pinned=pinned, limit=limit)
            return JSONResponse({"notes": notes})
        except Exception as e:
            return JSONResponse({"notes": [], "error": str(e)}, status_code=500)

    @app.get("/debug/artifacts")
    async def debug_artifacts(session: str | None = None, limit: int | None = 50):
        store = globals().get("ARTIFACTS_STORE")
        if store is None or not hasattr(store, "list_artifacts"):
            return JSONResponse({"artifacts": []})
        try:
            arts = store.list_artifacts(session_id=session, limit=limit)  # type: ignore[attr-defined]
            return JSONResponse({"artifacts": arts})
        except Exception as e:
            return JSONResponse({"artifacts": [], "error": str(e)}, status_code=500)

    @app.get("/debug/artifact")
    async def debug_artifact(id: str):  # noqa: A002
        try:
            store = globals().get("ARTIFACTS_STORE")
            if store is None:
                return JSONResponse({"error": "store_unavailable"}, status_code=400)
            col = getattr(store, "collection", None)
            if col is None:
                return JSONResponse({"error": "collection_unavailable"}, status_code=400)
            res = col.get(ids=[id], include=["documents", "metadatas", "ids"])  # type: ignore[attr-defined]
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

    @app.delete("/debug/artifacts")
    async def debug_delete_artifacts(session: str):
        store = globals().get("ARTIFACTS_STORE")
        if store is None or not hasattr(store, "delete_artifacts_by_session"):
            return JSONResponse({"ok": False, "error": "store_unavailable"}, status_code=400)
        try:
            store.delete_artifacts_by_session(session)  # type: ignore[attr-defined]
            try:
                LOGGER.log_event("artifacts_deleted_by_session", {"session_id": session})
            except Exception:
                pass
            return JSONResponse({"ok": True})
        except Exception as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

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
