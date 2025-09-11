from fastapi.testclient import TestClient


def test_responses_api_maps_to_chat(monkeypatch):
    from proxy import rag_proxy
    # Disable passthrough to test proxy mapping
    rag_proxy.RESP_CFG["passthrough"] = False

    # Stub upstream non-stream response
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
            payload = {
                "id": "chatcmpl_test",
                "object": "chat.completion",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            }
            import json as jl
            return DummyResponse(jl.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient, raising=True)

    client = TestClient(rag_proxy.app)
    body = {"model": "test", "input": "hello", "stream": False}
    r = client.post("/v1/responses", json=body)
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "response"
    assert data.get("output_text") == "ok"


def test_responses_api_streaming_emits_completed(monkeypatch):
    from proxy import rag_proxy
    # Disable passthrough to test proxy streaming mapping
    rag_proxy.RESP_CFG["passthrough"] = False

    # Stub streaming upstream SSE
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
        def stream(self, method: str, url: str, json: dict | None = None):
            chunks = [
                b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n",
                b"data: [DONE]\n\n",
            ]
            return DummyStreamCM(DummyStreamResponse(chunks))

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient, raising=True)
    client = TestClient(rag_proxy.app)
    with client.stream("POST", "/v1/responses", json={"model": "m", "input": "hi", "stream": True}) as r:
        assert r.status_code == 200
        data = b"".join(r.iter_bytes()).decode("utf-8", errors="ignore")
        assert "event: response.output_text.delta" in data
        assert "event: response.message.delta" in data
        assert "event: response.message.done" in data
        assert "event: response.completed" in data
