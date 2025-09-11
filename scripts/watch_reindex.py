#!/usr/bin/env python3
"""
Watch configured repos and incrementally update the Chroma index on file changes.

Usage:
  python scripts/watch_reindex.py --config config.yaml --debounce-ms 500

Notes:
- Uses config.paths.{repos, include_exts, ignore_globs}
- On create/modify: re-chunk + re-embed file, replacing prior entries for that path
- On delete: remove any chunks for that file
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, Any, List, Set

import yaml
import chromadb

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileSystemEvent, FileMovedEvent

# Reuse chunking logic and lazy sentence-transformers embedder
from indexer.utils import should_ignore, is_included, file_to_chunks
from proxy.artifacts import Embedder


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class IndexUpdater:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        retrieval = cfg["retrieval"]
        self.persist_dir = retrieval["chroma_persist_dir"]
        self.collection_name = retrieval["collection"]
        self.embed_model = retrieval["embedding_model"]
        self.target_tokens = retrieval["chunk_target_tokens"]
        self.overlap_tokens = retrieval["chunk_overlap_tokens"]
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.coll = self.client.get_or_create_collection(name=self.collection_name, metadata={"hnsw:space": "cosine"})
        self.embedder = Embedder(self.embed_model)

    def reindex_file(self, path: str) -> None:
        # Replace per-file: delete previous then insert fresh chunks
        try:
            self.coll.delete(where={"file_path": path})
        except Exception:
            pass
        chunks = file_to_chunks(path, self.target_tokens, self.overlap_tokens)
        if not chunks:
            print(f"[index] cleared (no chunks): {path}")
            return
        docs, ids, metas = [], [], []
        for c in chunks:
            ids.append(f"{path}:{c['start_line']}-{c['end_line']}")
            docs.append(c["text"])
            metas.append({
                "file_path": c["file_path"],
                "start_line": c["start_line"],
                "end_line": c["end_line"],
            })
        # batch embeds to avoid spikes
        batch = 256
        for i in range(0, len(docs), batch):
            d = docs[i:i+batch]
            m = metas[i:i+batch]
            idb = ids[i:i+batch]
            embs = self.embedder.embed(d)
            self.coll.upsert(documents=d, embeddings=embs, metadatas=m, ids=idb)
        print(f"[index] updated: {path} ({len(docs)} chunks)")

    def delete_file(self, path: str) -> None:
        try:
            self.coll.delete(where={"file_path": path})
            print(f"[index] deleted: {path}")
        except Exception as e:
            print(f"[index] delete failed {path}: {e}")


class DebouncedQueue:
    def __init__(self, updater: IndexUpdater, include_exts: List[str], ignore_globs: List[str], debounce_ms: int):
        self.updater = updater
        self.include_exts = include_exts
        self.ignore_globs = ignore_globs
        self.debounce_ms = debounce_ms / 1000.0
        self.pending_update: Set[str] = set()
        self.pending_delete: Set[str] = set()
        self.last_run = 0.0

    def enqueue_update(self, path: str) -> None:
        if should_ignore(path, self.ignore_globs) or not is_included(path, self.include_exts):
            return
        if os.path.isdir(path):
            return
        self.pending_update.add(path)

    def enqueue_delete(self, path: str) -> None:
        if should_ignore(path, self.ignore_globs) or not is_included(path, self.include_exts):
            return
        self.pending_delete.add(path)

    def maybe_flush(self) -> None:
        now = time.time()
        if (now - self.last_run) < self.debounce_ms:
            return
        self.last_run = now
        # Resolve conflicts: deletes override updates
        to_delete = set(self.pending_delete)
        to_update = {p for p in self.pending_update if p not in to_delete}
        self.pending_delete.clear()
        self.pending_update.clear()
        for p in sorted(to_delete):
            self.updater.delete_file(p)
        for p in sorted(to_update):
            try:
                self.updater.reindex_file(p)
            except Exception as e:
                print(f"[index] update failed {p}: {e}")


class Handler(FileSystemEventHandler):
    def __init__(self, q: DebouncedQueue):
        super().__init__()
        self.q = q

    def on_created(self, event: FileSystemEvent):
        self.q.enqueue_update(event.src_path)

    def on_modified(self, event: FileSystemEvent):
        self.q.enqueue_update(event.src_path)

    def on_deleted(self, event: FileSystemEvent):
        self.q.enqueue_delete(event.src_path)

    def on_moved(self, event: FileMovedEvent):
        self.q.enqueue_delete(event.src_path)
        self.q.enqueue_update(event.dest_path)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Watch and incrementally reindex files")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--debounce-ms", type=int, default=500)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    updater = IndexUpdater(cfg)

    paths = cfg["paths"]
    repos = paths["repos"]
    include_exts = paths["include_exts"]
    ignore_globs = paths["ignore_globs"]

    q = DebouncedQueue(updater, include_exts, ignore_globs, args.debounce_ms)

    handler = Handler(q)
    observer = Observer()
    for root in repos:
        observer.schedule(handler, path=root, recursive=True)
        print(f"[watch] {root}")
    observer.start()
    print("[watch] incremental reindex running. Ctrl+C to stop.")
    try:
        while True:
            time.sleep(0.2)
            q.maybe_flush()
    except KeyboardInterrupt:
        print("[watch] stopping…")
        observer.stop()
    observer.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

