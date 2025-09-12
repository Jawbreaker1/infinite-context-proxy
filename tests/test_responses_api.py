from fastapi.testclient import TestClient
from contextlib import asynccontextmanager


class DummyStreamResponse:
    def __init__(self, chunks, status_code=200, headers=None, body: bytes | None = None):
        self._chunks = chunks
        self.status_code = status_code
        self.headers = headers or {"content-type": "text/event-stream"}
        self._body = body

    async def aiter_bytes(self):
        for c in self._chunks:
            yield c

    async def aread(self):
        return self._body or b""


def test_responses_api_streaming_text_and_completed(monkeypatch):
    from proxy import rag_proxy

    # Stub streaming upstream SSE with two text deltas then DONE

    @asynccontextmanager
    async def fake_stream_post(endpoint: str, headers: dict, json: dict):
        chunks = [
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n",
            b"data: [DONE]\n\n",
        ]
        yield DummyStreamResponse(chunks)

    monkeypatch.setattr(rag_proxy.UPSTREAM, "stream_post", fake_stream_post, raising=True)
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

    @asynccontextmanager
    async def fake_stream_post_tc(endpoint: str, headers: dict, json: dict):
        # Combined tool call args and finish_reason in the same chunk
        chunks = [
            b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"do_it\",\"arguments\":\"\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            b"data: [DONE]\n\n",
        ]
        yield DummyStreamResponse(chunks)

    monkeypatch.setattr(rag_proxy.UPSTREAM, "stream_post", fake_stream_post_tc, raising=True)
    client = TestClient(rag_proxy.app)
    with client.stream("POST", "/v1/responses", json={"model": "m", "input": "hi", "stream": True}) as r:
        assert r.status_code == 200
        data = b"".join(r.iter_bytes()).decode("utf-8", errors="ignore")
        assert "\ndata: {\"type\": \"response.output_item.done\", \"item\": {\"type\": \"function_call\"" in data
        assert "\"name\": \"do_it\"" in data
        # Arguments may be empty or partial; just assert the field exists
        assert "\"arguments\":" in data
        assert "\ndata: {\"type\": \"response.completed\"" in data
