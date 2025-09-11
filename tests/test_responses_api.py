from fastapi.testclient import TestClient


def test_responses_api_streaming_text_and_completed(monkeypatch):
    from proxy import rag_proxy

    # Stub streaming upstream SSE with two text deltas then DONE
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
        def stream(self, method: str, url: str, headers: dict | None = None, json: dict | None = None):
            chunks = [
                b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n",
                b"data: [DONE]\n\n",
            ]
            return DummyStreamCM(DummyStreamResponse(chunks))

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient, raising=True)
    client = TestClient(rag_proxy.app)
    with client.stream("POST", "/v1/responses", json={"model": "m", "input": "hi", "stream": True}) as r:
        assert r.status_code == 200
        data = b"".join(r.iter_bytes()).decode("utf-8", errors="ignore")
        # Expect typed events
        assert "\ndata: {\"type\": \"response.created\"" in data
        assert "\ndata: {\"type\": \"response.output_text.delta\", \"delta\": \"Hello\"}" in data
        assert "\ndata: {\"type\": \"response.output_text.delta\", \"delta\": \" world\"}" in data
        assert "\ndata: {\"type\": \"response.completed\"" in data


def test_responses_api_streaming_tool_call_maps_to_output_item(monkeypatch):
    from proxy import rag_proxy

    # Stub streaming tool-call SSE from chat.completions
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
        def stream(self, method: str, url: str, headers: dict | None = None, json: dict | None = None):
            # Two fragments of tool call args and a finish_reason=tool_calls
            chunks = [
                b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"do_it\",\"arguments\":\"{\\\\\"a\\\\\":1\"}}]}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\",\\\\\"b\\\\\":2}\"}}],\"role\":\"assistant\"}}]\n\n",
                b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
                b"data: [DONE]\n\n",
            ]
            return DummyStreamCM(DummyStreamResponse(chunks))

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient, raising=True)
    client = TestClient(rag_proxy.app)
    with client.stream("POST", "/v1/responses", json={"model": "m", "input": "hi", "stream": True}) as r:
        assert r.status_code == 200
        data = b"".join(r.iter_bytes()).decode("utf-8", errors="ignore")
        assert "\ndata: {\"type\": \"response.output_item.done\", \"item\": {\"type\": \"function_call\"" in data
        assert "\"name\": \"do_it\"" in data
        assert "\"arguments\": \"{\\\"a\\\":1,\\\"b\\\":2}\"" in data or "\\\"a\\\"" in data
        assert "\ndata: {\"type\": \"response.completed\"" in data
