"""Artifact ingestion for assistant-emitted code blocks.

Provides an Embedder (sentence-transformers) and an ArtifactStore that writes
embeddings + documents into a dedicated Chroma collection.
"""

from __future__ import annotations

from typing import List, Dict, Optional, Any
import hashlib
import uuid
import chromadb


class Embedder:
    """Lazy sentence-transformers embedder for offline use.

    Model is loaded on first call to embed(), avoiding heavy init at import time.
    """

    def __init__(self, model_name: str):
        self._model_name = model_name
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # lazy import
            self._model = SentenceTransformer(self._model_name)

    def embed(self, texts: List[str]) -> List[List[float]]:
        self._ensure_model()
        return self._model.encode(texts, convert_to_numpy=True).tolist()


class ArtifactStore:
    """Insert assistant artifacts into a persistent Chroma collection."""

    def __init__(self, persist_dir: str, collection: str, embedder: Embedder):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = embedder

    @staticmethod
    def _make_id(file_path: str, text: str) -> str:
        h = hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:12]
        return f"artifact:{file_path}:{h}"

    def add_artifacts(self, items: List[Dict[str, str]]):
        """Upsert a batch of artifacts.

        Each item should include: text, file_path, and optional metadata like session_id.
        """
        if not items:
            return
        docs, ids, metas = [], [], []
        for it in items:
            text = it.get("text", "")
            file_path = it.get("file_path", "artifact.txt")
            ids.append(self._make_id(file_path, text))
            docs.append(text)
            meta = {
                "file_path": file_path,
                "source": it.get("source", "assistant"),
                "session_id": it.get("session_id"),
            }
            metas.append(meta)
        embs = self.embedder.embed(docs)
        self.collection.upsert(documents=docs, embeddings=embs, metadatas=metas, ids=ids)

    def list_artifacts(self, session_id: Optional[str] = None, limit: Optional[int] = 50) -> List[Dict[str, Any]]:
        """Return non-note artifacts. Optionally filter by session_id.

        Chroma does not support a convenient NOT filter; fetch by session and filter client-side.
        """
        where = {"session_id": session_id} if session_id is not None else None
        res = self.collection.get(where=where, include=["documents", "metadatas", "ids"])  # type: ignore[arg-type]
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        ids = res.get("ids") or []
        out: List[Dict[str, Any]] = []
        for i, doc in enumerate(docs):
            meta = metas[i] if i < len(metas) else {}
            idv = ids[i] if i < len(ids) else None
            # Skip notes (type == note)
            if isinstance(meta, dict) and meta.get("type") == "note":
                continue
            out.append({
                "id": idv,
                "text": doc,
                **(meta or {}),
            })
        if limit is not None:
            out = out[: int(limit)]
        return out

    def add_notes(self, notes: List[Dict[str, Any]]):
        """Upsert a batch of notes with stable IDs for easy updates/deletes.

        Each note item fields: note_id (optional), content (or text), title, tags, pinned, session_id.
        """
        if not notes:
            return []
        docs, ids, metas = [], [], []
        out_ids: List[str] = []
        for it in notes:
            text = it.get("content") or it.get("text") or ""
            note_id = it.get("note_id") or uuid.uuid4().hex[:12]
            full_id = f"note:{note_id}"
            ids.append(full_id)
            out_ids.append(note_id)
            docs.append(text)
            file_path = it.get("file_path") or f"notes/{note_id}.md"
            meta = {
                "type": "note",
                "file_path": file_path,
                "title": it.get("title"),
                "tags": it.get("tags"),
                "pinned": bool(it.get("pinned", False)),
                "session_id": it.get("session_id"),
            }
            metas.append(meta)
        embs = self.embedder.embed(docs)
        self.collection.upsert(documents=docs, embeddings=embs, metadatas=metas, ids=ids)
        return out_ids

    def list_notes(self, session_id: Optional[str] = None, pinned: Optional[bool] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return notes filtered by session and/or pinned flag.

        Chroma's where requires a single top-level operator; use $and when combining.
        """
        clauses: List[Dict[str, Any]] = [{"type": "note"}]
        if session_id is not None:
            clauses.append({"session_id": session_id})
        if pinned is not None:
            clauses.append({"pinned": bool(pinned)})
        where: Dict[str, Any]
        if len(clauses) == 1:
            where = clauses[0]
        else:
            where = {"$and": clauses}
        res = self.collection.get(where=where, include=["documents", "metadatas", "embeddings", "uris"])
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        ids = res.get("ids") or []
        out: List[Dict[str, Any]] = []
        for i, doc in enumerate(docs):
            out.append({
                "id": ids[i] if i < len(ids) else None,
                "note_id": (ids[i].split(":", 1)[1] if i < len(ids) and ids[i].startswith("note:") else ids[i] if i < len(ids) else None),
                "text": doc,
                **(metas[i] if i < len(metas) and metas[i] else {}),
            })
        if limit:
            out = out[: int(limit)]
        return out

    def delete_note_by_id(self, note_id: str) -> None:
        full_id = note_id if note_id.startswith("note:") else f"note:{note_id}"
        self.collection.delete(ids=[full_id])

    def delete_notes_by_session(self, session_id: str) -> None:
        where = {"$and": [{"type": "note"}, {"session_id": session_id}]}
        self.collection.delete(where=where)

    def delete_artifacts_by_session(self, session_id: str) -> None:
        """Delete all non-note artifacts for a given session.

        Notes are stored with ids starting with "note:" and metadata type="note".
        Artifacts do not have type="note" and their ids start with "artifact:".
        We fetch by session_id and prune non-note ids before deleting.
        """
        res = self.collection.get(
            where={"session_id": session_id}, include=["ids", "metadatas"]
        )
        ids = res.get("ids") or []
        metas = res.get("metadatas") or []
        del_ids = []
        for i, idv in enumerate(ids):
            if isinstance(idv, str) and idv.startswith("artifact:"):
                del_ids.append(idv)
            else:
                # Backstop: if metadata indicates a note, skip; else delete
                meta = metas[i] if i < len(metas) else {}
                if not meta or meta.get("type") != "note":
                    if isinstance(idv, str):
                        del_ids.append(idv)
        if del_ids:
            self.collection.delete(ids=del_ids)
