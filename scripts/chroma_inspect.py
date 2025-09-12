#!/usr/bin/env python3
"""ChromaDB inspection utility for Infinite Context Proxy.

Features:
  - list: list collections
  - stats: collection stats (count)
  - query: run a text query and print top results
  - show: fetch a single item by id

Usage examples:
  python scripts/chroma_inspect.py list
  python scripts/chroma_inspect.py stats --collection code_chunks
  python scripts/chroma_inspect.py query --text "how to pack" --top-k 5
  python scripts/chroma_inspect.py show --id "path/file.py:10-30"
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict

import yaml


def load_cfg(path: str | None = None) -> Dict[str, Any]:
    cfg_path = path or os.environ.get("ICP_CONFIG", "config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def connect_client(persist_dir: str):
    import chromadb

    return chromadb.PersistentClient(path=persist_dir)


def list_collections(client) -> None:
    cols = client.list_collections() or []
    for c in cols:
        # chromadb returns Collection objects; print their name attribute if available
        name = getattr(c, "name", None) or getattr(c, "_name", None) or str(c)
        print(name)


def get_collection(client, name: str):
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def stats_collection(col) -> None:
    try:
        cnt = col.count()
    except Exception:
        # fallback count via .get(limit=...)
        res = col.get(include=["ids"]) or {}
        ids = res.get("ids") or []
        cnt = len(ids)
    print(f"name: {getattr(col, 'name', '<collection>')}\ncount: {cnt}")


def query_collection(col, text: str, top_k: int) -> None:
    res = col.query(
        query_texts=[text],
        n_results=top_k,
        include=["documents", "metadatas", "distances", "uris"],
    )
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    ids = (res.get("ids") or [[]])[0]
    for i, doc in enumerate(docs):
        meta = metas[i] if i < len(metas) else {}
        dist = dists[i] if i < len(dists) else None
        _id = ids[i] if i < len(ids) else None
        sim = (1.0 - float(dist)) if isinstance(dist, (int, float)) else None
        file_path = (meta or {}).get("file_path") or (meta or {}).get("rel_path")
        start_line = (meta or {}).get("start_line")
        end_line = (meta or {}).get("end_line")
        print("== result ==")
        print(f"id: {_id}")
        print(f"score: {sim if sim is not None else 'n/a'}")
        if file_path is not None:
            print(f"file: {file_path}:{start_line}-{end_line}")
        print((doc or "").strip())
        print()


def show_by_id(col, _id: str) -> None:
    res = col.get(ids=[_id], include=["documents", "metadatas", "embeddings", "uris"]) or {}
    docs = res.get("documents") or []
    metas = res.get("metadatas") or []
    ids = res.get("ids") or []
    if not docs:
        print("not found")
        return
    print(f"id: {ids[0] if ids else _id}")
    print("metadata:")
    print(metas[0] if metas else {})
    print("document:")
    print(docs[0])


def main() -> None:
    ap = argparse.ArgumentParser(description="ChromaDB inspection tool")
    ap.add_argument("command", choices=["list", "stats", "query", "show"]) 
    ap.add_argument("--config", dest="config", default=None, help="Path to config.yaml")
    ap.add_argument("--persist-dir", dest="persist", default=None, help="Override persist dir")
    ap.add_argument("--collection", dest="collection", default=None, help="Collection name")
    ap.add_argument("--text", dest="text", default=None, help="Query text")
    ap.add_argument("--top-k", dest="top_k", type=int, default=10)
    ap.add_argument("--id", dest="id", default=None)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    persist_dir = args.persist or cfg["retrieval"]["chroma_persist_dir"]
    client = connect_client(persist_dir)

    if args.command == "list":
        return list_collections(client)

    coll_name = args.collection or cfg["retrieval"]["collection"]
    col = get_collection(client, coll_name)

    if args.command == "stats":
        return stats_collection(col)
    if args.command == "query":
        if not args.text:
            raise SystemExit("--text is required for query")
        return query_collection(col, args.text, args.top_k)
    if args.command == "show":
        if not args.id:
            raise SystemExit("--id is required for show")
        return show_by_id(col, args.id)


if __name__ == "__main__":
    main()

