from typing import List, Dict, Any, Optional
import chromadb

class Retriever:
    def __init__(
        self,
        persist_dir: str,
        collection: str,
        embed_model: Optional[str] = None,
        device: str = "auto",
        min_relevance: float = 0.0,
        per_file_limit: Optional[int] = None,
    ):
        # Chroma 1.x PersistentClient
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )

        # Embedding setup (matches indexer model to avoid dim mismatches)
        self.embed_model_name = embed_model
        self.min_relevance_default = float(min_relevance or 0.0)
        self.per_file_limit_default = per_file_limit
        self.model = None
        if self.embed_model_name:
            try:
                from sentence_transformers import SentenceTransformer
                # Auto-select device (cuda > mps > cpu)
                if device == "auto":
                    try:
                        import torch
                        if torch.cuda.is_available():
                            device_sel = "cuda"
                        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                            device_sel = "mps"
                        else:
                            device_sel = "cpu"
                    except Exception:
                        device_sel = "cpu"
                else:
                    device_sel = device
                self.model = SentenceTransformer(self.embed_model_name, device=device_sel)
            except Exception:
                # If embedding model cannot be loaded, fall back to server-side query_texts
                self.model = None

    def _to_similarity(self, dist: Optional[float]) -> float:
        if dist is None:
            return 0.0
        sim = 1.0 - dist
        if sim < 0.0:
            sim = 0.0
        if sim > 1.0:
            sim = 1.0
        return sim

    def _embed(self, text: str) -> Optional[list]:
        if not self.model or not text:
            return None
        try:
            vec = self.model.encode([text], convert_to_numpy=True, batch_size=1)
            return vec[0].tolist()  # plain python list for Chroma
        except Exception:
            return None

    def query(
        self,
        query_text: str,
        top_k: int = 20,
        min_score: Optional[float] = None,
        per_file_limit: Optional[int] = None,
        include_ids: bool = True,
    ) -> List[Dict[str, Any]]:
        if not query_text:
            return []

        use_min = self.min_relevance_default if min_score is None else float(min_score)
        use_limit = self.per_file_limit_default if per_file_limit is None else per_file_limit

        # Build Chroma query
        kwargs = {
            "n_results": top_k,
            # NOTE: Chroma does not accept "ids" in include; ids are always returned.
            "include": ["documents", "metadatas", "distances"],
        }
        emb = self._embed(query_text)
        if emb is not None:
            kwargs["query_embeddings"] = [emb]
        else:
            # Fallback to server-side embedding (requires collection embedding function)
            kwargs["query_texts"] = [query_text]

        res = self.collection.query(**kwargs)

        docs: List[Dict[str, Any]] = []
        docs0 = (res.get("documents") or [[]])[0]
        if not docs0:
            return docs
        metas0 = (res.get("metadatas") or [[{}]])[0]
        dists0 = (res.get("distances") or [[None]])[0]
        ids0 = (res.get("ids") or [[None]])[0] if include_ids else [None] * len(docs0)

        for i, doc in enumerate(docs0):
            meta = metas0[i] or {}
            sim = self._to_similarity(dists0[i])
            if sim < use_min:
                continue
            file_path = meta.get("file_path") or meta.get("rel_path")
            start_line = meta.get("start_line")
            end_line = meta.get("end_line")
            chunk_id = ids0[i]
            synth_id = f"{file_path}:{start_line}-{end_line}"
            docs.append({
                "text": doc,
                "score": sim,
                "file_path": file_path,
                "start_line": start_line,
                "end_line": end_line,
                "id": synth_id,
                "chunk_id": chunk_id,
            })

        # Sort by similarity desc
        docs.sort(key=lambda x: x["score"], reverse=True)

        # Optional per-file diversity cap
        if use_limit:
            seen: Dict[str, int] = {}
            filtered: List[Dict[str, Any]] = []
            for d in docs:
                fp = d.get("file_path") or ""
                cnt = seen.get(fp, 0)
                if cnt < int(use_limit):
                    filtered.append(d)
                    seen[fp] = cnt + 1
            docs = filtered

        return docs
