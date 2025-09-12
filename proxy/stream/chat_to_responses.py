from __future__ import annotations

import json
from typing import Any, AsyncIterator


async def translate_httpx_stream_to_responses(
    r: Any,
    response_id: str,
    model: str,
    logger: Any,
    endpoint: str,
) -> AsyncIterator[bytes]:
    """Translate an httpx streaming Chat Completions response into Codex Responses SSE bytes.

    Expects `r` to be an object with attributes: `status_code`, `headers` (dict-like),
    `aiter_bytes()` (async iterator of bytes), and `aread()`.
    """

    ctype = (r.headers.get("content-type") or "").lower()
    logger.log_event(
        "responses_upstream_connected",
        {"endpoint": endpoint, "request_id": response_id, "status": r.status_code, "content_type": ctype},
    )

    created_payload = {
        "type": "response.created",
        "response": {"id": response_id, "model": model},
    }
    yield b"event: response.created\n"
    yield f"data: {json.dumps(created_payload)}\n\n".encode("utf-8")

    if r.status_code != 200:
        text = await r.aread()
        err_text = text.decode("utf-8", "replace") if isinstance(text, (bytes, bytearray)) else str(text)
        logger.log_event(
            "responses_upstream_non_200",
            {"endpoint": endpoint, "request_id": response_id, "status": r.status_code, "body_len": len(err_text)},
        )
        fail_payload = {
            "type": "response.failed",
            "response": {"error": {"message": err_text, "type": "upstream_error", "status": r.status_code}},
        }
        yield b"event: response.failed\n"
        yield f"data: {json.dumps(fail_payload)}\n\n".encode("utf-8")
        done_payload = {"type": "response.completed", "response": {"id": response_id}}
        yield b"event: response.completed\n"
        yield f"data: {json.dumps(done_payload)}\n\n".encode("utf-8")
        return

    if not ctype.startswith("text/event-stream"):
        body = await r.aread()
        try:
            obj = json.loads(body.decode("utf-8", "replace"))
        except Exception:
            obj = {}
        logger.log_event("responses_upstream_non_sse", {"endpoint": endpoint, "request_id": response_id})
        choices = obj.get("choices") or []
        assistant_text = ""
        if choices:
            msg = choices[0].get("message") or {}
            content_full = msg.get("content") or ""
            if isinstance(content_full, str) and content_full:
                assistant_text = content_full
                delta_payload = {"type": "response.output_text.delta", "delta": content_full}
                yield b"event: response.output_text.delta\n"
                yield f"data: {json.dumps(delta_payload)}\n\n".encode("utf-8")
        if assistant_text:
            item = {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": assistant_text}],
            }
            yield b"event: response.output_item.done\n"
            yield f"data: {json.dumps({'type': 'response.output_item.done', 'item': item})}\n\n".encode("utf-8")
        done_payload = {"type": "response.completed", "response": {"id": response_id}}
        yield b"event: response.completed\n"
        yield f"data: {json.dumps(done_payload)}\n\n".encode("utf-8")
        return

    # SSE streaming path
    buf = ""
    first_delta_logged = False
    assistant_agg: list[str] = []
    emitted_final_item = False
    tool_call_state = {"active": False, "name": None, "args": [], "call_id": None}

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
                    if assistant_agg and not tool_call_state["active"] and not emitted_final_item:
                        item = {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "".join(assistant_agg)}],
                        }
                        yield b"event: response.output_item.done\n"
                        yield f"data: {json.dumps({'type': 'response.output_item.done', 'item': item})}\n\n".encode("utf-8")
                        emitted_final_item = True
                    done_payload = {"type": "response.completed", "response": {"id": response_id}}
                    yield b"event: response.completed\n"
                    yield f"data: {json.dumps(done_payload)}\n\n".encode("utf-8")
                    return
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
                    assistant_agg.append(text_piece)
                    if not first_delta_logged:
                        logger.log_event("responses_first_delta", {"endpoint": endpoint, "request_id": response_id})
                        first_delta_logged = True
                    yield b"event: response.output_text.delta\n"
                    yield f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': text_piece})}\n\n".encode("utf-8")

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

                finish = choices[0].get("finish_reason")
                if isinstance(finish, str) and finish:
                    if finish == "tool_calls":
                        # Prefer accumulated state; if not present, try to read from this delta
                        if not tool_call_state["active"]:
                            tcs_now = delta.get("tool_calls")
                            if isinstance(tcs_now, list) and tcs_now:
                                tc = tcs_now[0] or {}
                                tool_call_state["active"] = True
                                tool_call_state["call_id"] = tc.get("id") or tool_call_state["call_id"]
                                fn_now = tc.get("function") or {}
                                tool_call_state["name"] = fn_now.get("name") or tool_call_state["name"]
                                args_now = fn_now.get("arguments")
                                if isinstance(args_now, str) and args_now:
                                    tool_call_state["args"].append(args_now)

                        if tool_call_state["active"]:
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
