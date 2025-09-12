from typing import List, Dict, Any, Tuple, Optional
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text))
except Exception:
    def count_tokens(text: str) -> int:
        return max(1, int(len(text) / 4))

def _content_to_text(content: Any) -> str:
    # Normalize OpenAI-style content which may be a string or list of parts
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(p.get("text", "") or "")
        return " ".join([x for x in parts if x])
    return str(content or "")

def msg_token_estimate(m: Dict[str, Any]) -> int:
    # Count visible text + (optionally) tool call name/args
    text = _content_to_text(m.get("content", ""))
    tc = m.get("tool_calls") or []
    if isinstance(tc, list) and tc:
        extra = []
        for t in tc:
            if not isinstance(t, dict):
                continue
            fn = (t.get("function") or {})
            name = str(fn.get("name", "") or "")
            args = fn.get("arguments", "")
            # arguments are usually a JSON string already
            extra.append((name + " " + (args if isinstance(args, str) else str(args))).strip())
        if extra:
            text = (text + " " + " ".join(extra)).strip()
    return count_tokens(text)

def segment_history(messages: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """
    Group messages into segments: each 'user' message and the following assistant/tool
    messages up to (but not including) the next 'user'.
    """
    segs: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "user":
            if current:
                segs.append(current)
            current = [m]
        else:
            if not current:
                current = [m]
            else:
                current.append(m)
    if current:
        segs.append(current)
    return segs

def flatten(segs: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for s in segs:
        out.extend(s)
    return out

def trim_segments_to_budget(messages: List[Dict[str, Any]], cap_tokens: int, keep_last_n_user: int = 1) -> List[Dict[str, Any]]:
    """
    Trim *segments* from the start (oldest first) to fit cap_tokens, but always keep the
    most recent `keep_last_n_user` user segments intact.
    """
    segs = segment_history([m for m in messages if m.get("role") != "system"])
    kept: List[List[Dict[str, Any]]] = []
    total = 0
    # walk from newest to oldest, accumulating until cap, but ensure min recent segments
    for idx, seg in enumerate(reversed(segs)):
        seg_tokens = sum(msg_token_estimate(m) for m in seg)
        if total + seg_tokens <= cap_tokens or len(kept) < keep_last_n_user:
            kept.append(seg)
            total += seg_tokens
        else:
            break
    kept = list(reversed(kept))
    return flatten(kept)

def tools_active(messages: List[Dict[str, Any]]) -> bool:
    """
    True if the tail of the conversation (after the last user) includes assistant.tool_calls
    or tool messages.
    """
    for m in reversed(messages):
        role = m.get("role")
        if role == "user":
            break
        if (role == "assistant" and m.get("tool_calls")) or role == "tool":
            return True
    return False

def trim_messages_to_budget(messages: List[Dict[str, str]], cap_tokens: int) -> List[Dict[str, str]]:
    """
    Trim from the *start* (oldest first) to keep the most recent history within cap_tokens.
    """
    total = sum(count_tokens(m.get("content","")) for m in messages)
    if total <= cap_tokens:
        return messages
    trimmed = []
    running = 0
    # Keep tail
    for m in reversed(messages):
        c = m.get("content","")
        t = count_tokens(c)
        if running + t <= cap_tokens:
            trimmed.append(m)
            running += t
        else:
            # Take partial? For simplicity, drop entirely when overflow occurs.
            pass
        if running >= cap_tokens:
            break
    return list(reversed(trimmed))

def build_retrieval_block(chunks: List[Dict[str, Any]], cap_tokens: int) -> Tuple[str, List[str], int]:
    """
    Build a structured block for retrieved context. Returns (text_block, kept_ids, token_count).
    Emits no header if no chunks are kept.
    """
    kept_ids: List[str] = []
    out_lines: List[str] = []
    used = 0
    for ch in chunks:
        header = f"```file:{ch['file_path']}:{ch['start_line']}-{ch['end_line']}\n"
        body = (ch.get("text") or "").rstrip("\n")
        footer = "\n```\n"
        block = header + body + footer
        tok = count_tokens(block)
        if used + tok > cap_tokens:
            break
        if not out_lines:
            out_lines.extend(["### Retrieved Context", "Use the following code/document snippets for reference when helpful.", ""])
        out_lines.append(block)
        used += tok
        kept_ids.append(ch.get("id") or ch.get("chunk_id") or f"{ch.get('file_path')}:{ch.get('start_line')}-{ch.get('end_line')}")
    return ("\n".join(out_lines) if out_lines else ""), kept_ids, used


def build_pinned_block(notes: List[Dict[str, Any]], cap_tokens: int) -> Tuple[str, List[str], int]:
    """
    Build a compact block for pinned notes (decisions/insights). Returns (text, kept_ids, tokens).
    """
    if not notes or cap_tokens <= 0:
        return "", [], 0
    out_lines: List[str] = []
    kept_ids: List[str] = []
    used = 0
    header = "### Pinned Notes\nKey decisions and next steps to preserve across turns.\n\n"
    used += count_tokens(header)
    if used >= cap_tokens:
        return "", [], 0
    out_lines.append(header)
    for n in notes:
        text = str(n.get("text") or n.get("content") or "").strip()
        if not text:
            continue
        bullet = f"- {text}\n"
        tok = count_tokens(bullet)
        if used + tok > cap_tokens:
            break
        out_lines.append(bullet)
        used += tok
        nid = n.get("id") or n.get("note_id")
        if isinstance(nid, str):
            kept_ids.append(nid)
    return ("".join(out_lines) if out_lines else ""), kept_ids, used

def pack_request(
    cfg: Dict[str, Any],
    incoming_messages: List[Dict[str, str]],
    retrieved_chunks: List[Dict[str, Any]],
    base_system_prompt: str,
    pinned_notes: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """
    Return (packed_messages, pack_meta)
    """
    budgets = cfg["budgets"]
    sys_cap = int(budgets["system_tokens_cap"])
    hist_cap = int(budgets["history_tokens_cap"])
    ret_cap = int(budgets["retrieved_tokens_cap"])
    pin_cap = int(budgets.get("pinned_tokens_cap", 0) or 0)
    max_input = int(budgets["max_input_tokens"])
    margin = int(budgets["margin_tokens"])

    # Build system prompt (trim if needed)
    sys_prompt = base_system_prompt.strip()
    if count_tokens(sys_prompt) > sys_cap:
        # crude trim
        sys_prompt = sys_prompt[: max(100, int(len(sys_prompt) * sys_cap / count_tokens(sys_prompt)))]
    system_msg = {"role": "system", "content": sys_prompt}

    # Segment-aware history trim with a minimum of recent user turns kept
    history_policy = (cfg.get("packing", {}) or {}).get("history_policy", {}) if isinstance(cfg.get("packing"), dict) else {}
    keep_last_n_user = int(history_policy.get("keep_last_n_user", 1))
    history = [m for m in incoming_messages if m.get("role") != "system"]
    history = trim_segments_to_budget(history, hist_cap, keep_last_n_user=keep_last_n_user)

    # Conditionally include retrieval (skip during tool handshakes if configured)
    skip_when_tools = bool((cfg.get("packing", {}) or {}).get("skip_when_tools_present", False))
    use_retrieval = bool(retrieved_chunks) and not (skip_when_tools and tools_active(incoming_messages))
    retrieval_msg = None
    kept_ids: List[str] = []
    ret_tokens = 0
    # Pinned notes (optional block)
    pinned_msg = None
    pinned_ids: List[str] = []
    pinned_tokens = 0
    if pin_cap > 0 and pinned_notes:
        pin_block, pinned_ids, pinned_tokens = build_pinned_block(pinned_notes, pin_cap)
        if pin_block:
            pinned_msg = {"role": "system", "content": pin_block}
    if use_retrieval:
        retrieval_block, kept_ids, ret_tokens = build_retrieval_block(retrieved_chunks, ret_cap)
        if retrieval_block:
            retrieval_msg = {"role": "system", "content": retrieval_block}

    # Combine
    packed = [system_msg] + ([pinned_msg] if pinned_msg else []) + ([retrieval_msg] if retrieval_msg else []) + history

    # Final clamp: ensure overall <= max_input - margin
    def total_tokens(msgs: List[Dict[str, Any]]) -> int:
        return sum(msg_token_estimate(m) for m in msgs)

    hard_cap = max(1, max_input - margin)

    # 1) Shave pinned notes first (reduce bullets) if over cap
    def total_tokens(msgs: List[Dict[str, Any]]) -> int:
        return sum(msg_token_estimate(m) for m in msgs)

    hard_cap = max(1, max_input - margin)

    if pinned_msg and total_tokens(packed) > hard_cap and pin_cap > 0 and pinned_notes:
        # progressively drop bullets
        k = len(pinned_notes)
        while k > 0 and total_tokens(packed) > hard_cap:
            k -= 1
            block, pinned_ids2, pinned_tokens2 = build_pinned_block(pinned_notes[:k], pin_cap)
            if block:
                pinned_msg["content"] = block
                pinned_ids = pinned_ids2
                pinned_tokens = pinned_tokens2
            else:
                # remove pinned entirely
                packed = [system_msg] + ([retrieval_msg] if retrieval_msg else []) + history
                pinned_msg = None
                pinned_ids = []
                pinned_tokens = 0
                break

    # 2) Shave retrieval next by progressively keeping fewer chunks
    if retrieval_msg and total_tokens(packed) > hard_cap:
        # Gradually reduce number of chunks used in the retrieval block
        k = len(retrieved_chunks)
        while k > 0 and total_tokens(packed) > hard_cap:
            k -= 1
            block, kept_ids2, ret_tokens2 = build_retrieval_block(retrieved_chunks[:k], ret_cap)
            if block:
                retrieval_msg["content"] = block
                kept_ids = kept_ids2
                ret_tokens = ret_tokens2
            else:
                # Remove the retrieval message entirely
                packed = [system_msg] + ([pinned_msg] if pinned_msg else []) + history
                retrieval_msg = None
                kept_ids = []
                ret_tokens = 0
                break

    # 3) If still too big, drop oldest history segments
    if total_tokens(packed) > hard_cap and history:
        segs = segment_history(history)
        while segs and total_tokens([system_msg] + ([pinned_msg] if pinned_msg else []) + ([retrieval_msg] if retrieval_msg else []) + flatten(segs)) > hard_cap:
            # drop the oldest segment
            segs.pop(0)
        history = flatten(segs)
        packed = [system_msg] + ([pinned_msg] if pinned_msg else []) + ([retrieval_msg] if retrieval_msg else []) + history

    meta = {
        "kept_retrieval_ids": kept_ids,
        "retrieval_tokens": ret_tokens,
        "input_tokens_est": total_tokens(packed),
        "skipped_retrieval_due_to_tools": bool(retrieved_chunks) and not use_retrieval,
        "pinned_tokens": pinned_tokens,
    }
    return packed, meta
