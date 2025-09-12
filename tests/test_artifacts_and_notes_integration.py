import os
from contextlib import contextmanager
from fastapi.testclient import TestClient


@contextmanager
def temp_dir(prefix: str = "tmp_artifacts_"):
    import tempfile, shutil
    path = tempfile.mkdtemp(prefix=prefix)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class DummyEmbedder:
    def __init__(self, dim: int = 8):
        self.dim = dim
    def embed(self, texts):
        return [[0.0 for _ in range(self.dim)] for _ in texts]


def _make_store(persist_dir: str, collection: str):
    from proxy.artifacts import ArtifactStore
    return ArtifactStore(persist_dir=persist_dir, collection=collection, embedder=DummyEmbedder())


def test_notes_roundtrip_with_chroma_store(monkeypatch):
    # Use a real ArtifactStore against a temp Chroma dir with a dummy embedder
    from proxy import rag_proxy

    with temp_dir() as tmp:
        store = _make_store(tmp, "notes_test")
        monkeypatch.setattr(rag_proxy, "ARTIFACTS_STORE", store, raising=False)

        client = TestClient(rag_proxy.app)

        # Create two notes in a session
        r = client.post("/notes", json={"note_id": "n1", "content": "Decision: Proceed", "pinned": True, "session_id": "s1"})
        assert r.status_code == 200 and r.json().get("ok")
        r = client.post("/notes", json={"note_id": "n2", "content": "Next steps: tests", "session_id": "s1"})
        assert r.status_code == 200 and r.json().get("ok")

        # List notes filtered by session
        r = client.get("/notes", params={"session": "s1"})
        data = r.json()
        note_ids = [n.get("note_id") for n in data.get("notes", [])]
        assert set(note_ids) >= {"n1", "n2"}

        # Delete single note
        r = client.delete("/notes/n2")
        assert r.status_code == 200 and r.json().get("ok")
        r = client.get("/notes", params={"session": "s1"})
        remain = [n.get("note_id") for n in r.json().get("notes", [])]
        assert "n1" in remain and "n2" not in remain

        # Delete the rest by session
        r = client.delete("/notes", params={"session": "s1"})
        assert r.status_code == 200 and r.json().get("ok")
        r = client.get("/notes", params={"session": "s1"})
        assert r.json().get("notes") == []


def test_artifact_ingest_and_delete_by_session(monkeypatch):
    # Exercise ingest via a non-streaming chat completion with a fenced file
    from proxy import rag_proxy

    with temp_dir() as tmp:
        store = _make_store(tmp, "artifacts_test")
        monkeypatch.setattr(rag_proxy, "ARTIFACTS_STORE", store, raising=False)
        # Enable ingest config
        rag_proxy.CFG.setdefault("ingest", {})
        rag_proxy.CFG["ingest"]["enable_chat_artifacts"] = True
        rag_proxy.INGEST_CFG.update(rag_proxy.CFG["ingest"])  # reflect runtime

        class DummyResponse:
            def __init__(self, content: bytes):
                self.content = content
                self.headers = {"content-type": "application/json"}
                self.status_code = 200

        class DummyAsyncClient:
            def __init__(self, *a, **k):
                pass
            async def __aenter__(self):
                return self
            async def __aexit__(self, exc_type, exc, tb):
                return False
            async def post(self, url: str, headers: dict, json: dict):
                # Assistant returns a fenced file block
                payload = {
                    "id": "chatcmpl_test",
                    "object": "chat.completion",
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "Here is a file.\n```file:hello.py\nprint('hi')\n```\n",
                        }
                    }],
                }
                import json as jl
                return DummyResponse(jl.dumps(payload).encode("utf-8"))

        monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient, raising=True)

        client = TestClient(rag_proxy.app)
        body = {"model": "test-model", "stream": False, "messages": [{"role": "user", "content": "hello"}]}
        r = client.post("/v1/chat/completions", json=body, headers={"X-Session-Id": "s2"})
        assert r.status_code == 200

        # Verify artifact is present via store listing
        arts = store.list_artifacts(session_id="s2", limit=50)
        assert any(a.get("file_path") == "hello.py" for a in arts)

        # Delete artifacts by session using store and verify removal
        store.delete_artifacts_by_session("s2")
        arts_after = store.list_artifacts(session_id="s2", limit=50)
        assert arts_after == []
