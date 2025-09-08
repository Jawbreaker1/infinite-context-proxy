\
    import os
    import re
    from typing import Iterable, List, Dict, Tuple, Optional
    try:
        import tiktoken
        _ENC = tiktoken.get_encoding("cl100k_base")
        def _count_tokens(text: str) -> int:
            return len(_ENC.encode(text))
    except Exception:
        # Fallback rough estimate
        def _count_tokens(text: str) -> int:
            return max(1, int(len(text) / 4))

    def should_ignore(path: str, ignore_globs: List[str]) -> bool:
        from fnmatch import fnmatch
        norm = path.replace("\\", "/")
        return any(fnmatch(norm, pat) for pat in ignore_globs)

    def is_included(path: str, include_exts: List[str]) -> bool:
        ext = os.path.splitext(path)[1].lower()
        return ext in include_exts

    def read_text_safely(path: str) -> Optional[str]:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        except Exception:
            return None

    def logical_blocks(lines: List[str]) -> List[Tuple[int, int, str]]:
        """
        Heuristic splitter: preferentially break at 'def', 'class', or similar markers,
        but fallback to paragraph-sized blocks.
        Returns list of (start_line, end_line_exclusive, text).
        """
        n = len(lines)
        cur = 0
        blocks = []
        re_mark = re.compile(r'^\s*(def |class |function |# |//|/\*|\* )')
        while cur < n:
            # find a marker ahead
            next_mark = cur + 1
            while next_mark < n and not re_mark.match(lines[next_mark]):
                next_mark += 1
            # slice
            start = cur
            end = next_mark if next_mark <= n else n
            text = "".join(lines[start:end])
            if text.strip():
                blocks.append((start, end, text))
            cur = end
        if not blocks:
            whole = "".join(lines)
            return [(0, n, whole)]
        return blocks

    def chunk_by_tokens(text: str, start_line: int, target_tokens: int, overlap_tokens: int) -> List[Tuple[int, int, str]]:
        """
        Chunk a text region into ~target_tokens pieces, overlapping by overlap_tokens.
        Returns list of (start_line_abs, end_line_abs, chunk_text).
        """
        lines = text.splitlines(keepends=True)
        # Precompute line token counts
        line_tokens = [ _count_tokens(l) for l in lines ]
        chunks = []
        i = 0
        n = len(lines)
        while i < n:
            tok_sum = 0
            j = i
            while j < n and tok_sum + line_tokens[j] <= target_tokens:
                tok_sum += line_tokens[j]
                j += 1
            if j == i:  # very long line; force include
                j = min(i + 1, n)
            chunk_text = "".join(lines[i:j])
            chunks.append((start_line + i, start_line + j, chunk_text))
            if j >= n:
                break
            # Overlap
            bwd = 0
            while bwd < j and bwd < overlap_tokens and i + j - bwd - 1 >= 0:
                # crude: assume ~1 token per 4 chars -> overlap by lines until ~overlap_tokens
                bwd += line_tokens[max(i, j - bwd - 1)]
                if bwd >= overlap_tokens:
                    break
            # Move i forward but keep some overlap
            i = max(i + 1, j - (j - i) // 3)  # mild overlap fallback if above is too rough
        return chunks

    def file_to_chunks(path: str, target_tokens: int, overlap_tokens: int) -> List[Dict]:
        content = read_text_safely(path)
        if content is None:
            return []
        lines = content.splitlines(keepends=True)
        blocks = logical_blocks(lines)
        chunks = []
        for (s, e, txt) in blocks:
            for (cs, ce, ctext) in chunk_by_tokens(txt, s, target_tokens, overlap_tokens):
                chunks.append({
                    "file_path": path,
                    "start_line": cs + 1,  # 1-based
                    "end_line": ce,
                    "text": ctext
                })
        return chunks
