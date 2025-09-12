from fastapi.testclient import TestClient
from contextlib import asynccontextmanager


def test_responses_function_call_roundtrip(monkeypatch):
    from proxy import rag_proxy

    # First turn: model initiates a function call via chat.completions SSE
    class DummyStreamResponse1:
        def __init__(self, chunks, status_code=200, headers=None, body=None):
            self._chunks = chunks
            self.status_code = status_code
            self.headers = headers or {"content-type": "text/event-stream"}
            self._body = body

        async def aiter_bytes(self):
            for c in self._chunks:
                yield c

        async def aread(self):
            return self._body or b""

    @asynccontextmanager
    async def fake_stream_post_1(endpoint: str, headers: dict, json: dict):
        # Combined tool call and finish in one chunk
        chunks = [
            b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"do_it\",\"arguments\":\"\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            b"data: [DONE]\n\n",
        ]
        yield DummyStreamResponse1(chunks)

    monkeypatch.setattr(rag_proxy.UPSTREAM, "stream_post", fake_stream_post_1, raising=True)

    client = TestClient(rag_proxy.app)
    with client.stream("POST", "/v1/responses", json={
        "model": "m",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]}],
        "tools": [{"type": "function", "function": {"name": "do_it", "parameters": {"type": "object", "properties": {}}}}],
        "stream": True,
    }) as r:
        s1 = b"".join(r.iter_bytes()).decode("utf-8", errors="ignore")
        assert r.status_code == 200
        assert "\ndata: {\"type\": \"response.output_item.done\", \"item\": {\"type\": \"function_call\"" in s1
        assert "\"call_id\": \"call_1\"" in s1
        assert "\ndata: {\"type\": \"response.completed\"" in s1

    # Second turn: user (client) sends function_call_output; ensure proxy maps to tool message with tool_call_id
    captured_payloads = []

    class DummyStreamResponse2:
        def __init__(self, chunks, status_code=200, headers=None, body=None):
            self._chunks = chunks
            self.status_code = status_code
            self.headers = headers or {"content-type": "text/event-stream"}
            self._body = body

        async def aiter_bytes(self):
            for c in self._chunks:
                yield c

        async def aread(self):
            return self._body or b""

    @asynccontextmanager
    async def fake_stream_post_2(endpoint: str, headers: dict, json: dict):
        captured_payloads.append(json)
        # Now return a simple assistant message
        chunks = [
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            b"data: [DONE]\n\n",
        ]
        yield DummyStreamResponse2(chunks)

    monkeypatch.setattr(rag_proxy.UPSTREAM, "stream_post", fake_stream_post_2, raising=True)

    with client.stream("POST", "/v1/responses", json={
        "model": "m",
        "input": [{
            "type": "function_call_output",
            "call_id": "call_1",
            "output": {"success": True, "content": "ok"}
        }],
        "stream": True,
    }) as r2:
        s2 = b"".join(r2.iter_bytes()).decode("utf-8", errors="ignore")
        assert r2.status_code == 200
        assert "\ndata: {\"type\": \"response.output_text.delta\", \"delta\": \"done\"}" in s2
        assert "\ndata: {\"type\": \"response.completed\"" in s2

    # Verify the forwarded chat payload included a tool message with tool_call_id
    assert captured_payloads, "expected at least one forwarded payload"
    forwarded = captured_payloads[-1]
    msgs = forwarded.get("messages") or []
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_1" for m in msgs)
