from fastapi.testclient import TestClient
import pytest


def test_notes_crud(monkeypatch):
    from proxy import rag_proxy
    if not hasattr(rag_proxy, "INGEST_CFG"):
        pytest.skip("Notes API not available in this phase")

    # Enable ingest config
    rag_proxy.CFG.setdefault("ingest", {})
    rag_proxy.CFG["ingest"]["enable_chat_artifacts"] = True
    rag_proxy.INGEST_CFG.update(rag_proxy.CFG["ingest"])  # reflect

    # In-memory store stub
    class MemStore:
        def __init__(self):
            self.items = {}
        def add_notes(self, notes):
            ids = []
            for n in notes:
                nid = n.get("note_id") or "id1"
                self.items[nid] = {
                    "id": f"note:{nid}",
                    "note_id": nid,
                    "text": n.get("content", ""),
                    "file_path": n.get("file_path") or f"notes/{nid}.md",
                    "pinned": bool(n.get("pinned", False)),
                    "session_id": n.get("session_id"),
                }
                ids.append(nid)
            return ids
        def list_notes(self, session_id=None, pinned=None, limit=None):
            vals = list(self.items.values())
            if session_id is not None:
                vals = [v for v in vals if v.get("session_id") == session_id]
            if pinned is not None:
                vals = [v for v in vals if bool(v.get("pinned")) == bool(pinned)]
            if limit:
                vals = vals[: int(limit)]
            return vals
        def delete_note_by_id(self, note_id: str):
            nid = note_id.split(":", 1)[1] if note_id.startswith("note:") else note_id
            self.items.pop(nid, None)
        def delete_notes_by_session(self, session_id: str):
            rem = [k for k, v in self.items.items() if v.get("session_id") == session_id]
            for k in rem:
                self.items.pop(k, None)

    store = MemStore()
    monkeypatch.setattr(rag_proxy, "ARTIFACTS_STORE", store, raising=False)

    client = TestClient(rag_proxy.app)

    # Create a pinned note
    r = client.post("/notes", json={"note_id": "n1", "content": "remember me", "pinned": True, "session_id": "s1"})
    assert r.status_code == 200 and r.json().get("ok")

    # List by session
    r = client.get("/notes", params={"session": "s1"})
    data = r.json()
    assert any(n.get("note_id") == "n1" for n in data.get("notes", []))

    # Delete by id
    r = client.delete("/notes/n1")
    assert r.status_code == 200 and r.json().get("ok")

    # Recreate and then delete by session
    client.post("/notes", json={"note_id": "n2", "content": "hello", "session_id": "s2"})
    r = client.delete("/notes", params={"session": "s2"})
    assert r.status_code == 200 and r.json().get("ok")
