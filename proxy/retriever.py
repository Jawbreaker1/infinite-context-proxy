\
    from typing import List, Dict, Any, Tuple
    import chromadb
    from chromadb.config import Settings

    class Retriever:
        def __init__(self, persist_dir: str, collection: str):
            self.client = chromadb.Client(Settings(
                is_persistent=True,
                persist_directory=persist_dir
            ))
            self.collection = self.client.get_or_create_collection(name=collection, metadata={"hnsw:space": "cosine"})

        def query(self, query_text: str, top_k: int = 20) -> List[Dict[str, Any]]:
            res = self.collection.query(query_texts=[query_text], n_results=top_k, include=["documents", "metadatas", "distances", "embeddings"])
            docs = []
            if not res["documents"]:
                return docs
            for i, doc in enumerate(res["documents"][0]):
                meta = res["metadatas"][0][i]
                dist = res["distances"][0][i]
                docs.append({
                    "text": doc,
                    "score": 1.0 - (dist or 0.0),  # cosine similarity approx
                    "file_path": meta.get("file_path"),
                    "start_line": meta.get("start_line"),
                    "end_line": meta.get("end_line"),
                    "id": f"{meta.get('file_path')}:{meta.get('start_line')}-{meta.get('end_line')}"
                })
            # Simple re-rank by score (higher is better)
            docs.sort(key=lambda x: x["score"], reverse=True)
            return docs
