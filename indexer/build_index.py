"""
Build a Chroma index for code/doc files, chunked by function/class-ish regions.
"""
import os
import sys
import yaml
from typing import List
from indexer.utils import should_ignore, is_included, file_to_chunks

import chromadb  # Chroma 1.x API


def load_config(cfg_path: str) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def gather_files(repos: List[str], include_exts: List[str], ignore_globs: List[str]) -> List[str]:
    files: List[str] = []
    for root in repos:
        for dirpath, _, filenames in os.walk(root):
            # prune ignored dirs quickly
            path_dir = os.path.join(dirpath, "")
            if should_ignore(path_dir, ignore_globs):
                continue
            for fn in filenames:
                path = os.path.join(dirpath, fn)
                if should_ignore(path, ignore_globs):
                    continue
                if is_included(path, include_exts):
                    files.append(path)
    # de-dup and sort for stable batching
    return sorted(list(dict.fromkeys(files)))


def main(cfg_path: str = "config.yaml"):
    cfg = load_config(cfg_path)
    retrieval = cfg["retrieval"]
    paths = cfg["paths"]

    # Prepare repo roots for repo-relative IDs
    repo_roots = [os.path.abspath(p) for p in paths["repos"]]

    def nearest_root(p: str) -> str:
        ap = os.path.abspath(p)
        matches = [r for r in repo_roots if os.path.commonpath([ap, r]) == r]
        return max(matches, key=len) if matches else ""

    # Cap very large files (e.g., vendored bundles)
    max_bytes = int(paths.get("max_file_bytes", 2_000_000))

    persist_dir = retrieval["chroma_persist_dir"]
    collection_name = retrieval["collection"]
    embed_provider = retrieval["embedding_provider"]
    embed_model = retrieval["embedding_model"]
    target_tokens = retrieval["chunk_target_tokens"]
    overlap_tokens = retrieval["chunk_overlap_tokens"]

    os.makedirs(persist_dir, exist_ok=True)

    # Use PersistentClient for Chroma 1.x
    client = chromadb.PersistentClient(path=persist_dir)
    coll = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    files = gather_files(paths["repos"], paths["include_exts"], paths["ignore_globs"])
    print(f"Indexing {len(files)} files...")
    total_chunks = 0

    # Choose embedding function
    if embed_provider == "sentence_transformers":
        from sentence_transformers import SentenceTransformer

        # Embedding knobs
        batch_size = int(retrieval.get("embed_batch_size", 64))
        device = retrieval.get("device", "auto")

        # Auto-select device (cuda > mps > cpu)
        if device == "auto":
            try:
                import torch
                if torch.cuda.is_available():
                    device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"
            except Exception:
                device = "cpu"

        model = SentenceTransformer(embed_model, device=device)

        def embed_batch(texts: List[str]):
            return model.encode(texts, convert_to_numpy=True, batch_size=batch_size).tolist()
    else:
        raise ValueError(f"Unsupported embedding provider: {embed_provider}")

    # Build chunks and upsert in batches
    all_docs: List[str] = []
    all_ids: List[str] = []
    all_meta: List[dict] = []
    batch = 0

    for path in files:
        # Skip overly large files
        try:
            if os.path.getsize(path) > max_bytes:
                continue
        except OSError:
            # If the file disappears or can't be stat'ed, skip it
            continue

        # Compute repo-relative path and remember which repo root we matched
        root = nearest_root(path)
        rel_path = os.path.relpath(path, root) if root else path

        chunks = file_to_chunks(path, target_tokens, overlap_tokens)
        if not chunks:
            continue
        total_chunks += len(chunks)
        for c in chunks:
            doc_id = f"{rel_path}:{c['start_line']}-{c['end_line']}"
            all_ids.append(doc_id)
            all_docs.append(c["text"])
            all_meta.append({
                "repo": root,
                "rel_path": rel_path,
                "file_path": c["file_path"],
                "start_line": c["start_line"],
                "end_line": c["end_line"],
            })
        if len(all_docs) >= 256:
            embs = embed_batch(all_docs)
            coll.upsert(documents=all_docs, embeddings=embs, metadatas=all_meta, ids=all_ids)
            batch += 1
            print(f"Upserted batch {batch} ({len(all_docs)} chunks)")
            all_docs, all_ids, all_meta = [], [], []

    if all_docs:
        embs = embed_batch(all_docs)
        coll.upsert(documents=all_docs, embeddings=embs, metadatas=all_meta, ids=all_ids)
        print(f"Upserted final batch ({len(all_docs)} chunks)")

    print(f"Index build complete. Files: {len(files)}, chunks: {total_chunks}")


if __name__ == "__main__":
    cfg = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    main(cfg)