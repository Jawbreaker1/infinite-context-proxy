import json as jsonlib
from typing import Any

import types
import contextlib
from fastapi.testclient import TestClient
import pytest


def test_models_and_health_endpoints(monkeypatch):
    # Import after any potential monkeypatching
    from proxy import rag_proxy

    # Ensure a predictable model name for the test
    monkeypatch.setattr(rag_proxy, "MODEL_NAME", "test-model", raising=False)

    client = TestClient(rag_proxy.app)
    r = client.get("/v1/models")
    assert r.status_code == 200
    data = r.json()
    assert data["data"][0]["id"] == "test-model"

    r2 = client.get("/healthz")
    assert r2.status_code == 200
    assert r2.text == "ok"


def test_chat_completions_non_stream(monkeypatch):
    from proxy import rag_proxy

    # Stub retriever to avoid DB calls and guarantee retrieval present
    class StubRetriever:
        def query(self, q: str, top_k: int = 20, min_score=None, per_file_limit=None):
            return [{
                "text": "print('hi')\n",
                "score": 0.99,
                "file_path": "x.py",
                "start_line": 1,
                "end_line": 2,
                "id": "x.py:1-2",
            }]

    monkeypatch.setattr(rag_proxy, "RETRIEVER", StubRetriever(), raising=False)

    # Stub httpx.AsyncClient to avoid network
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
            payload = {
                "id": "chatcmpl_test",
                "object": "chat.completion",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            }
            return DummyResponse(jsonlib.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient, raising=True)

    client = TestClient(rag_proxy.app)
    body = {
        "model": "test-model",
        "stream": False,
        "messages": [{"role": "user", "content": "hello"}],
    }
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200
    j = r.json()
    assert j["object"] in {"chat.completion", "chat.completion.chunk"}


def test_chat_completions_ingests_artifacts(monkeypatch):
    from proxy import rag_proxy
    if not hasattr(rag_proxy, "INGEST_CFG"):
        pytest.skip("Artifacts ingest not available in this phase")

    # Enable ingest in proxy config
    cfg = rag_proxy.CFG
    cfg.setdefault("ingest", {})
    cfg["ingest"]["enable_chat_artifacts"] = True
    cfg["ingest"]["artifacts_collection"] = "chat_artifacts_test"
    rag_proxy.INGEST_CFG.update(cfg["ingest"])  # reflect runtime toggle

    # Stub artifact store to capture ingested items (no embeddings)
    class StubStore:
        def __init__(self):
            self.items = []
        def add_artifacts(self, items):
            self.items.extend(items)

    stub_store = StubStore()
    monkeypatch.setattr(rag_proxy, "ARTIFACTS_STORE", stub_store, raising=False)

    # Ensure retriever is harmless
    class StubRetriever:
        def query(self, q: str, top_k: int = 20, min_score=None, per_file_limit=None):
            return []
    monkeypatch.setattr(rag_proxy, "RETRIEVER", StubRetriever(), raising=False)
    monkeypatch.setattr(rag_proxy, "ARTIFACTS_RETRIEVER", None, raising=False)

    # Dummy upstream returns assistant content with a file fence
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
            return DummyResponse(jsonlib.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient, raising=True)

    client = TestClient(rag_proxy.app)
    body = {"model": "test-model", "stream": False, "messages": [{"role": "user", "content": "hello"}]}
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200
    # Verify the stub store saw the artifact
    assert any(it.get("file_path") == "hello.py" for it in stub_store.items)


def test_chat_completions_ingests_artifacts_streaming(monkeypatch):
    from proxy import rag_proxy
    if not hasattr(rag_proxy, "INGEST_CFG"):
        pytest.skip("Artifacts ingest not available in this phase")

    # Enable ingest + streaming capture
    cfg = rag_proxy.CFG
    cfg.setdefault("ingest", {})
    cfg["ingest"]["enable_chat_artifacts"] = True
    cfg["ingest"]["capture_streaming"] = True
    cfg["ingest"]["artifacts_collection"] = "chat_artifacts_test_stream"
    rag_proxy.INGEST_CFG.update(cfg["ingest"])  # reflect runtime toggle

    # Stub artifact store to capture items
    class StubStore:
        def __init__(self):
            self.items = []
        def add_artifacts(self, items):
            self.items.extend(items)

    stub_store = StubStore()
    monkeypatch.setattr(rag_proxy, "ARTIFACTS_STORE", stub_store, raising=False)
    monkeypatch.setattr(rag_proxy, "ARTIFACTS_RETRIEVER", None, raising=False)
    # Also stub main retriever to avoid hitting Chroma during tests
    class StubRetriever:
        def query(self, q: str, top_k: int = 20):
            return []
    monkeypatch.setattr(rag_proxy, "RETRIEVER", StubRetriever(), raising=False)

    # Stub streaming client emitting SSE chunks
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
            # Minimal OpenAI-like SSE: delta content chunks and DONE
            chunks = [
                b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"content\":\"Here is a file.\\n\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"content\":\"```file:hello.py\\n\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"content\":\"print('hi')\\n\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"content\":\"```\\n\"}}]}\n\n",
                b"data: [DONE]\n\n",
            ]
            return DummyStreamCM(DummyStreamResponse(chunks))

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient, raising=True)

    client = TestClient(rag_proxy.app)
    body = {"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "hello"}]}
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        assert r.status_code == 200
        # consume the stream (httpx: iter_bytes)
        _ = b"".join(r.iter_bytes())
    # After stream completes, artifacts should be ingested
    assert any(it.get("file_path") == "hello.py" for it in stub_store.items)
