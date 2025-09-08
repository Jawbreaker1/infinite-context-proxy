\
    from typing import List, Dict, Any, Tuple
    try:
        import tiktoken
        _ENC = tiktoken.get_encoding("cl100k_base")
        def count_tokens(text: str) -> int:
            return len(_ENC.encode(text))
    except Exception:
        def count_tokens(text: str) -> int:
            return max(1, int(len(text) / 4))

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
        """
        kept_ids = []
        out_lines = ["### Retrieved Context", "Use the following code/document snippets for reference when helpful.", ""]
        used = 0
        for ch in chunks:
            header = f"```file:{ch['file_path']}:{ch['start_line']}-{ch['end_line']}\n"
            body = ch["text"].rstrip("\n")
            footer = "\n```\n"
            block = header + body + footer
            tok = count_tokens(block)
            if used + tok > cap_tokens:
                break
            out_lines.append(block)
            used += tok
            kept_ids.append(ch["id"])
        return "\n".join(out_lines), kept_ids, used

    def pack_request(
        cfg: Dict[str, Any],
        incoming_messages: List[Dict[str, str]],
        retrieved_chunks: List[Dict[str, Any]],
        base_system_prompt: str
    ) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
        """
        Return (packed_messages, pack_meta)
        """
        budgets = cfg["budgets"]
        sys_cap = int(budgets["system_tokens_cap"])
        hist_cap = int(budgets["history_tokens_cap"])
        ret_cap = int(budgets["retrieved_tokens_cap"])
        max_input = int(budgets["max_input_tokens"])
        margin = int(budgets["margin_tokens"])

        # Build system prompt (trim if needed)
        sys_prompt = base_system_prompt.strip()
        if count_tokens(sys_prompt) > sys_cap:
            # crude trim
            sys_prompt = sys_prompt[: max(100, int(len(sys_prompt) * sys_cap / count_tokens(sys_prompt)))]
        system_msg = {"role": "system", "content": sys_prompt}

        # Split out history and user tail
        # Keep all messages but we'll trim history
        history = [m for m in incoming_messages if m["role"] != "system"]
        history = trim_messages_to_budget(history, hist_cap)

        # Build retrieval block
        retrieval_block, kept_ids, ret_tokens = build_retrieval_block(retrieved_chunks, ret_cap)
        retrieval_msg = {"role": "system", "content": retrieval_block}

        # Combine
        packed = [system_msg, retrieval_msg] + history

        # Final clamp: ensure overall <= max_input - margin
        def total_tokens(msgs): 
            return sum(count_tokens(m.get("content","")) for m in msgs)
        hard_cap = max(1, max_input - margin)
        while total_tokens(packed) > hard_cap and len(packed) > 2:
            # Drop oldest non-system message
            for i, m in enumerate(packed[2:], start=2):
                del packed[i]
                break

        meta = {
            "kept_retrieval_ids": kept_ids,
            "retrieval_tokens": ret_tokens,
            "input_tokens_est": total_tokens(packed),
        }
        return packed, meta
