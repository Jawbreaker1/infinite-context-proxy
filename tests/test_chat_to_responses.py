import asyncio

import pytest

from proxy.stream.chat_to_responses import translate_httpx_stream_to_responses


class DummyResp:
    def __init__(self, status_code: int, headers: dict, chunks: list[bytes], body: bytes | None = None):
        self.status_code = status_code
        self.headers = headers
        self._chunks = chunks
        self._body = body

    async def aiter_bytes(self):
        for c in self._chunks:
            yield c

    async def aread(self):
        return self._body or b""


class DummyLogger:
    def log_event(self, *_args, **_kwargs):
        pass


@pytest.mark.asyncio
async def test_translate_text_and_completed():
    r = DummyResp(
        200,
        {"content-type": "text/event-stream"},
        [
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
            b"data: [DONE]\n\n",
        ],
    )

    outs = []
    async for b in translate_httpx_stream_to_responses(r, "rid", "m", DummyLogger(), "/chat/completions"):
        outs.append(b.decode("utf-8", errors="ignore"))

    joined = "".join(outs)
    assert "\ndata: {\"type\": \"response.created\"" in joined
    assert "\ndata: {\"type\": \"response.output_text.delta\", \"delta\": \"Hello\"}" in joined
    assert "\ndata: {\"type\": \"response.completed\"" in joined


@pytest.mark.asyncio
async def test_translate_tool_call_emits_function_call_item():
    r = DummyResp(
        200,
        {"content-type": "text/event-stream"},
        [
            b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"do_it\",\"arguments\":\"{\\\\\"x\\\\\":1\"}}]}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            b"data: [DONE]\n\n",
        ],
    )

    outs = []
    async for b in translate_httpx_stream_to_responses(r, "rid", "m", DummyLogger(), "/chat/completions"):
        outs.append(b.decode("utf-8", errors="ignore"))
    joined = "".join(outs)
    assert "\ndata: {\"type\": \"response.output_item.done\", \"item\": {\"type\": \"function_call\"" in joined
    assert "\"call_id\": \"call_1\"" in joined

