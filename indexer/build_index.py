\
    """
    Build a Chroma index for code/doc files, chunked by function/class-ish regions.
    """
    import os
    import sys
    import yaml
    from pathlib import Path
    from typing import List, Dict
    from indexer.utils import should_ignore, is_included, file_to_chunks

    import chromadb
    from chromadb.config import Settings

    def load_config(cfg_path: str) -> dict:
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def gather_files(repos: List[str], include_exts: List[str], ignore_globs: List[str]) -> List[str]:
        files = []
        for root in repos:
            for dirpath, dirnames, filenames in os.walk(root):
                # prune ignored dirs quickly
                rel_dir = os.path.relpath(dirpath, start=root)
                joined = os.path.join(root, rel_dir)
                if should_ignore(os.path.join(joined, ""), ignore_globs):
                    continue
                for fn in filenames:
                    path = os.path.join(dirpath, fn)
                    if should_ignore(path, ignore_globs):
                        continue
                    if is_included(path, include_exts):
                        files.append(path)
        return sorted(list(dict.fromkeys(files)))

    def main(cfg_path: str = "config.yaml"):
        cfg = load_config(cfg_path)
        retrieval = cfg["retrieval"]
        paths = cfg["paths"]

        persist_dir = retrieval["chroma_persist_dir"]
        collection_name = retrieval["collection"]
        embed_provider = retrieval["embedding_provider"]
        embed_model = retrieval["embedding_model"]
        target_tokens = retrieval["chunk_target_tokens"]
        overlap_tokens = retrieval["chunk_overlap_tokens"]

        os.makedirs(persist_dir, exist_ok=True)
        client = chromadb.Client(Settings(
            is_persistent=True,
            persist_directory=persist_dir
        ))
        coll = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        files = gather_files(paths["repos"], paths["include_exts"], paths["ignore_globs"])
        print(f"Indexing {len(files)} files...")

        # Choose embedding function
        if embed_provider == "sentence_transformers":
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(embed_model)
            def embed_batch(texts: List[str]):
                return model.encode(texts, convert_to_numpy=True).tolist()
        else:
            raise ValueError(f"Unsupported embedding provider: {embed_provider}")

        # Build chunks
        all_docs = []
        all_ids = []
        all_meta = []
        batch = 0
        for path in files:
            chunks = file_to_chunks(path, target_tokens, overlap_tokens)
            if not chunks:
                continue
            for c in chunks:
                doc_id = f"{path}:{c['start_line']}-{c['end_line']}"
                all_ids.append(doc_id)
                all_docs.append(c["text"])
                all_meta.append({
                    "file_path": c["file_path"],
                    "start_line": c["start_line"],
                    "end_line": c["end_line"],
                })
            if len(all_docs) >= 256:
                # upsert in batches
                embs = embed_batch(all_docs)
                coll.upsert(documents=all_docs, embeddings=embs, metadatas=all_meta, ids=all_ids)
                batch += 1
                print(f"Upserted batch {batch} ({len(all_docs)} chunks)")
                all_docs, all_ids, all_meta = [], [], []

        if all_docs:
            embs = embed_batch(all_docs)
            coll.upsert(documents=all_docs, embeddings=embs, metadatas=all_meta, ids=all_ids)
            print(f"Upserted final batch ({len(all_docs)} chunks)")

        print("Index build complete.")

    if __name__ == "__main__":
        cfg = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
        main(cfg)
