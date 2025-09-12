from fastapi.testclient import TestClient
import pytest


def test_rolling_summary_non_stream(monkeypatch):
    from proxy import rag_proxy
    if not hasattr(rag_proxy, "SUMMARY_CFG"):
        pytest.skip("Rolling summary not available in this phase")

    # Enable summary with low thresholds
    rag_proxy.CFG.setdefault("summary", {})
    rag_proxy.CFG["summary"].update({
        "enable": True,
        "trigger_turns": 1,
        "update_cadence_turns": 1,
        "summary_max_tokens": 64,
    })
    rag_proxy.SUMMARY_CFG.update(rag_proxy.CFG["summary"])  # reflect

    # Stub store to capture pinned summary note
    class Store:
        def __init__(self):
            self.notes = []
        def add_notes(self, items):
            self.notes.extend(items)

    store = Store()
    monkeypatch.setattr(rag_proxy, "ARTIFACTS_STORE", store, raising=False)
    # Ensure ingest gate is enabled
    rag_proxy.CFG.setdefault("ingest", {})
    rag_proxy.CFG["ingest"]["enable_chat_artifacts"] = True
    rag_proxy.INGEST_CFG.update(rag_proxy.CFG["ingest"])  # reflect

    # Stub retriever and upstream: two calls expected (chat + summary)
    class StubRetriever:
        def query(self, q, top_k=5):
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
        async def post(self, url: str, headers: dict | None = None, json: dict | None = None):
            # Distinguish summarizer vs chat by system prompt content
            msgs = (json or {}).get("messages", [])
            if msgs and msgs[0].get("role") == "system" and "summarizer" in msgs[0].get("content", ""):
                payload = {"id":"sum","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"- Decision: Proceed\n- Next: Tests"}}]}
            else:
                payload = {"id":"chat","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"ok"}}]}
            import json as jl
            return DummyResponse(jl.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient, raising=True)

    client = TestClient(rag_proxy.app)
    body = {"model":"m","stream": False, "messages":[{"role":"user","content":"hi"}]}
    r = client.post("/v1/chat/completions", json=body, headers={"X-Session-ID": "s-test-summary"})
    assert r.status_code == 200
    assert any(n.get("pinned") for n in store.notes)
