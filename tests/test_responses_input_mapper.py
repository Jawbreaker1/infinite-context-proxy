from proxy.protocol.responses_input_mapper import messages_from_responses_body


def test_maps_function_call_output_to_tool_message():
    body = {
        "input": [
            {
                "type": "function_call_output",
                "call_id": "call_123",
                "output": {"success": True, "content": "ok"},
            }
        ]
    }
    msgs = messages_from_responses_body(body)
    assert len(msgs) == 1
    m = msgs[0]
    assert m["role"] == "tool"
    assert m["tool_call_id"] == "call_123"
    assert m["content"] == "ok"

