from fastapi.testclient import TestClient
import pytest


def test_weighted_retrieval_prefers_repo(monkeypatch):
    from proxy import rag_proxy
    if not hasattr(rag_proxy, "RETRIEVAL_CFG"):
        pytest.skip("Retrieval weighting not available in this phase")

    # Configure weights so repo outranks artifacts even with a lower base score
    rag_proxy.RETRIEVAL_CFG["repo_weight"] = 1.0
    rag_proxy.RETRIEVAL_CFG["artifacts_weight"] = 0.5
    rag_proxy.RETRIEVAL_CFG["keep_k"] = 2
    rag_proxy.RETRIEVAL_CFG["top_k"] = 5

    # Stub retrievers
    repo_item = {"text": "R", "score": 0.8, "file_path": "r.py", "start_line": 1, "end_line": 2, "id": "r.py:1-2"}
    art_item = {"text": "A", "score": 0.9, "file_path": "a.py", "start_line": 1, "end_line": 2, "id": "a.py:1-2"}

    class RepoStub:
        def query(self, q, top_k=5):
            return [repo_item]

    class ArtStub:
        def query(self, q, top_k=5):
            return [art_item]

    monkeypatch.setattr(rag_proxy, "RETRIEVER", RepoStub(), raising=False)
    monkeypatch.setattr(rag_proxy, "ARTIFACTS_RETRIEVER", ArtStub(), raising=False)

    # Trap the retrieval order passed into the packer
    captured = {}

    def fake_pack(cfg, incoming_messages, retrieved_chunks, base_system_prompt, **kwargs):
        captured["ids"] = [c["id"] for c in retrieved_chunks]
        # Minimal valid pack
        return ([{"role": "system", "content": "x"}] + incoming_messages, {"kept_retrieval_ids": captured["ids"]})

    monkeypatch.setattr(rag_proxy, "pack_request", fake_pack, raising=False)

    # Stub upstream non-streaming response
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
            return DummyResponse(b'{"object":"chat.completion","choices":[{"message":{"role":"assistant","content":"ok"}}]}')

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient, raising=True)

    client = TestClient(rag_proxy.app)
    body = {"model": "test-model", "stream": False, "messages": [{"role": "user", "content": "hello"}]}
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200
    # Ensure repo item comes first due to weighting
    assert captured.get("ids", [None])[0] == repo_item["id"]
