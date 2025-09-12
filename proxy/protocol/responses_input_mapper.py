from typing import Any, Dict, List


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

