#!/usr/bin/env python3
"""
Materialize code artifacts (and optional notes) from the Chroma artifacts store to files.

Usage examples:
  python scripts/materialize_artifacts.py --session my-session
  python scripts/materialize_artifacts.py --session my-session --dest .icp/materialized --mode overwrite
  python scripts/materialize_artifacts.py --include-notes --pattern "*.md" --dry-run

Artifacts are code blocks previously ingested from assistant responses with fences:
  ```file:path\n<code>\n```

Notes are session-scoped text items (pinned or regular). Include them with --include-notes.
"""

from __future__ import annotations

import argparse
import os
import sys
import yaml
from glob import fnmatch
from typing import Any, Dict, List

import chromadb


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def safe_join(base: str, rel: str) -> str:
    rel = rel.lstrip("/")
    norm = os.path.normpath(rel)
    if norm.startswith(".."):
        raise ValueError(f"unsafe relative path: {rel}")
    out = os.path.join(base, norm)
    # Containment check
    base_real = os.path.realpath(base)
    out_real = os.path.realpath(out)
    if not os.path.commonpath([base_real, out_real]) == base_real:
        raise ValueError(f"path traversal detected: {rel}")
    return out


def materialize(
    cfg_path: str,
    session: str | None,
    dest: str,
    include_notes: bool,
    pattern: str | None,
    mode: str,
    dry_run: bool,
) -> int:
    cfg = load_config(cfg_path)
    rcfg = cfg.get("retrieval", {})
    icfg = cfg.get("ingest", {})
    persist_dir = rcfg["chroma_persist_dir"]
    artifacts_collection = icfg.get("artifacts_collection", "chat_artifacts")

    client = chromadb.PersistentClient(path=persist_dir)
    coll = client.get_or_create_collection(name=artifacts_collection, metadata={"hnsw:space": "cosine"})

    where: Dict[str, Any] = {"source": "assistant"}
    # For notes, we use type=note; for code artifacts, no type field.
    # We fetch all assistant items then filter below to avoid negative queries.
    res = coll.get(include=["documents", "metadatas", "ids"], where=where)
    docs = res.get("documents") or []
    metas = res.get("metadatas") or []
    ids = res.get("ids") or []

    # Plan writes
    items: List[Dict[str, Any]] = []
    for i, text in enumerate(docs):
        meta = metas[i] if i < len(metas) and metas[i] else {}
        # Session filter
        if session and meta.get("session_id") != session:
            continue
        is_note = meta.get("type") == "note"
        if is_note and not include_notes:
            continue
        file_path = meta.get("file_path") or (f"notes/{ids[i]}.md" if is_note else f"artifact_{ids[i]}.txt")
        if pattern and not fnmatch.fnmatch(file_path, pattern):
            continue
        items.append({"id": ids[i], "text": text, "file_path": file_path, "is_note": is_note})

    if not items:
        print("No matching artifacts.")
        return 0

    # Group by file_path
    by_path: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_path.setdefault(it["file_path"], []).append(it)

    print(f"Planning to materialize {len(items)} chunks into {len(by_path)} files under {dest}")
    if dry_run:
        for path, group in by_path.items():
            print(f" - {path} (chunks: {len(group)})")
        return 0

    os.makedirs(dest, exist_ok=True)
    written = 0
    for rel_path, group in by_path.items():
        target = safe_join(dest, rel_path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if mode == "overwrite":
            # Use the last chunk for overwrite
            content = group[-1]["text"]
            with open(target, "w", encoding="utf-8") as f:
                f.write(content if content.endswith("\n") else content + "\n")
            written += 1
        elif mode == "append":
            with open(target, "a", encoding="utf-8") as f:
                for it in group:
                    f.write(it["text"])
                    if not it["text"].endswith("\n"):
                        f.write("\n")
            written += 1
        else:
            if os.path.exists(target):
                print(f"[skip exists] {rel_path}")
                continue
            with open(target, "w", encoding="utf-8") as f:
                f.write(group[-1]["text"] if group and group[-1]["text"].endswith("\n") else (group[-1]["text"] + "\n"))
            written += 1

    print(f"Wrote {written} files.")
    return 0


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Materialize artifacts/notes from Chroma to files")
    p.add_argument("--cfg", default="config.yaml", help="Path to config.yaml")
    p.add_argument("--session", default=None, help="Session ID to filter by (X-Session-ID)")
    p.add_argument("--dest", default=".icp/materialized", help="Destination folder root")
    p.add_argument("--include-notes", action="store_true", help="Also materialize notes (type=note)")
    p.add_argument("--pattern", default=None, help="fnmatch pattern over file_path (e.g., '*.py' or 'notes/*.md')")
    p.add_argument("--mode", choices=["append", "overwrite", "skip"], default="append", help="Write mode when multiple chunks target same file")
    p.add_argument("--dry-run", action="store_true", help="Plan but do not write files")
    args = p.parse_args(argv)

    try:
        return materialize(args.cfg, args.session, args.dest, args.include_notes, args.pattern, args.mode, args.dry_run)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

