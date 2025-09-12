from fastapi.testclient import TestClient
import pytest


def test_auto_notes_non_stream(monkeypatch):
    from proxy import rag_proxy
    if not hasattr(rag_proxy, "INGEST_CFG"):
        pytest.skip("Artifacts/notes ingest not available in this phase")

    # Enable artifacts + auto notes
    rag_proxy.CFG.setdefault("ingest", {})
    rag_proxy.CFG["ingest"]["enable_chat_artifacts"] = True
    rag_proxy.INGEST_CFG.update(rag_proxy.CFG["ingest"])  # reflect
    rag_proxy.CFG.setdefault("notes", {})
    rag_proxy.CFG["notes"]["auto_capture"] = True
    rag_proxy.CFG["notes"]["min_chars"] = 10
    rag_proxy.CFG["notes"]["capture_threshold"] = 1
    rag_proxy.CFG["notes"]["pinned_threshold"] = 2
    rag_proxy.NOTES_CFG.update(rag_proxy.CFG["notes"])  # reflect

    class StubStore:
        def __init__(self):
            self.notes = []
        def add_notes(self, items):
            self.notes.extend(items)
            return [it.get("note_id", str(i)) for i, it in enumerate(items)]

    stub_store = StubStore()
    monkeypatch.setattr(rag_proxy, "ARTIFACTS_STORE", stub_store, raising=False)

    # Stub retriever and upstream
    class StubRetriever:
        def query(self, q, top_k=5, min_score=None, per_file_limit=None):
            return []
    monkeypatch.setattr(rag_proxy, "RETRIEVER", StubRetriever(), raising=False)
    monkeypatch.setattr(rag_proxy, "ARTIFACTS_RETRIEVER", None, raising=False)

    class DummyResponse:
        def __init__(self, content: bytes):
            self.content = content

    class DummyAsyncClient:
        def __init__(self, *a, **k):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, exc_type, exc, tb):
            return False
        async def post(self, url: str, headers: dict, json: dict):
            msg = {
                "id": "chatcmpl_test",
                "object": "chat.completion",
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Decision: Use approach X.\nNext steps: Add unit tests."
                    }
                }],
            }
            import json as jl
            return DummyResponse(jl.dumps(msg).encode("utf-8"))

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient, raising=True)

    client = TestClient(rag_proxy.app)
    body = {"model": "test-model", "stream": False, "messages": [{"role": "user", "content": "hello"}]}
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200
    assert len(stub_store.notes) >= 1


def test_auto_notes_streaming(monkeypatch):
    from proxy import rag_proxy
    if not hasattr(rag_proxy, "INGEST_CFG"):
        pytest.skip("Artifacts/notes ingest not available in this phase")

    # Enable artifacts + auto notes + streaming capture
    rag_proxy.CFG.setdefault("ingest", {})
    rag_proxy.CFG["ingest"]["enable_chat_artifacts"] = True
    rag_proxy.CFG["ingest"]["capture_streaming"] = True
    rag_proxy.INGEST_CFG.update(rag_proxy.CFG["ingest"])  # reflect
    rag_proxy.CFG.setdefault("notes", {})
    rag_proxy.CFG["notes"]["auto_capture"] = True
    rag_proxy.CFG["notes"]["min_chars"] = 10
    rag_proxy.CFG["notes"]["capture_threshold"] = 1
    rag_proxy.CFG["notes"]["pinned_threshold"] = 2
    rag_proxy.NOTES_CFG.update(rag_proxy.CFG["notes"])  # reflect

    class StubStore:
        def __init__(self):
            self.notes = []
        def add_notes(self, items):
            self.notes.extend(items)
            return [it.get("note_id", str(i)) for i, it in enumerate(items)]

    stub_store = StubStore()
    monkeypatch.setattr(rag_proxy, "ARTIFACTS_STORE", stub_store, raising=False)
    monkeypatch.setattr(rag_proxy, "ARTIFACTS_RETRIEVER", None, raising=False)

    # Stub streaming SSE
    class DummyStreamResponse:
        def __init__(self, chunks):
            self._chunks = chunks
        async def aiter_bytes(self):
            for c in self._chunks:
                yield c

    class DummyStreamCM:
        def __init__(self, resp):
            self.resp = resp
        async def __aenter__(self):
            return self.resp
        async def __aexit__(self, exc_type, exc, tb):
            return False

    class DummyAsyncClient:
        def __init__(self, *a, **k):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, exc_type, exc, tb):
            return False
        def stream(self, method: str, url: str, headers: dict, json: dict):
            chunks = [
                b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"content\":\"Decision: Use approach X.\\n\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"content\":\"Next steps: Add unit tests.\"}}]}\n\n",
                b"data: [DONE]\n\n",
            ]
            return DummyStreamCM(DummyStreamResponse(chunks))

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient, raising=True)

    client = TestClient(rag_proxy.app)
    body = {"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "hello"}]}
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        assert r.status_code == 200
        _ = b"".join(r.iter_bytes())
    assert len(stub_store.notes) >= 1
