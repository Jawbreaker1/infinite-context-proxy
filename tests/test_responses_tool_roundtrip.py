from fastapi.testclient import TestClient


def test_responses_function_call_roundtrip(monkeypatch):
    from proxy import rag_proxy

    # First turn: model initiates a function call via chat.completions SSE
    class DummyStreamResponse1:
        def __init__(self, chunks):
            self._chunks = chunks
        async def aiter_bytes(self):
            for c in self._chunks:
                yield c

    class DummyStreamCM1:
        def __init__(self, resp):
            self.resp = resp
        async def __aenter__(self):
            return self.resp
        async def __aexit__(self, exc_type, exc, tb):
            return False

    class DummyAsyncClient1:
        def __init__(self, *a, **k):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, exc_type, exc, tb):
            return False
        def stream(self, method: str, url: str, headers: dict | None = None, json: dict | None = None):
            # Emit tool_calls fragments then finish_reason=tool_calls
            chunks = [
                b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"do_it\",\"arguments\":\"{\\\\\"x\\\\\":1\"}}]}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\",\\\\\"y\\\\\":2}\"}}],\"role\":\"assistant\"}}]\n\n",
                b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
                b"data: [DONE]\n\n",
            ]
            return DummyStreamCM1(DummyStreamResponse1(chunks))

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient1, raising=True)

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
        def __init__(self, chunks):
            self._chunks = chunks
        async def aiter_bytes(self):
            for c in self._chunks:
                yield c

    class DummyStreamCM2:
        def __init__(self, resp):
            self.resp = resp
        async def __aenter__(self):
            return self.resp
        async def __aexit__(self, exc_type, exc, tb):
            return False

    class DummyAsyncClient2:
        def __init__(self, *a, **k):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, exc_type, exc, tb):
            return False
        def stream(self, method: str, url: str, headers: dict | None = None, json: dict | None = None):
            captured_payloads.append(json)
            # Now return a simple assistant message
            chunks = [
                b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                b"data: [DONE]\n\n",
            ]
            return DummyStreamCM2(DummyStreamResponse2(chunks))

    monkeypatch.setattr(rag_proxy.httpx, "AsyncClient", DummyAsyncClient2, raising=True)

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

