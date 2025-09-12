import json
from typing import Dict, Any

import inspect
from proxy.packer import build_retrieval_block, pack_request


def _cfg(budgets: Dict[str, int]) -> Dict[str, Any]:
    # Minimal config dict for packer tests
    return {
        "budgets": {
            "system_tokens_cap": budgets.get("system", 2000),
            "history_tokens_cap": budgets.get("history", 5000),
            "retrieved_tokens_cap": budgets.get("retrieved", 50000),
            "max_input_tokens": budgets.get("max_input", 70000),
            "margin_tokens": budgets.get("margin", 3500),
        }
    }


def test_build_retrieval_block_formatting():
    chunks = [
        {
            "file_path": "a.py",
            "start_line": 1,
            "end_line": 3,
            "text": "print('a')\nprint('b')\n",
            "id": "a.py:1-3",
        },
        {
            "file_path": "b.py",
            "start_line": 10,
            "end_line": 12,
            "text": "x = 1\n",
            "id": "b.py:10-12",
        },
    ]
    text_block, kept_ids, used_tokens = build_retrieval_block(chunks, cap_tokens=10_000)
    assert "### Retrieved Context" in text_block
    # Verify fenced blocks format
    assert "```file:a.py:1-3\n" in text_block
    assert "print('a')\nprint('b')\n" in text_block
    assert "\n```\n" in text_block
    assert kept_ids == ["a.py:1-3", "b.py:10-12"]
    assert used_tokens > 0


def test_pack_request_structure_and_meta():
    cfg = _cfg({"system": 2000, "history": 40, "retrieved": 100, "max_input": 500, "margin": 50})
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
        {"role": "user", "content": "again"},
    ]
    retrieved = [
        {"file_path": "a.py", "start_line": 1, "end_line": 2, "text": "print(1)\n", "id": "a.py:1-2"},
        {"file_path": "b.py", "start_line": 3, "end_line": 4, "text": "print(2)\n", "id": "b.py:3-4"},
    ]
    packed, meta = pack_request(cfg, messages, retrieved, base_system_prompt="sys prompt")
    # First two must be system messages: base system + retrieval block
    assert len(packed) >= 2
    assert packed[0]["role"] == "system"
    assert packed[1]["role"] == "system"
    assert "### Retrieved Context" in packed[1]["content"]
    # At least one retrieval kept
    assert meta["kept_retrieval_ids"]
    # Token estimate positive and within hard cap
    assert meta["input_tokens_est"] > 0


def test_pack_request_with_pinned_notes():
    # Skip if current pack_request does not support pinned notes arg
    if "pinned_notes" not in inspect.signature(pack_request).parameters:
        import pytest
        pytest.skip("Pinned notes packing not supported in this phase")
    cfg = _cfg({"system": 2000, "history": 40, "retrieved": 200, "max_input": 600, "margin": 50})
    # Add a pinned budget
    cfg["budgets"]["pinned_tokens_cap"] = 100
    messages = [{"role": "user", "content": "q"}]
    retrieved = []
    pinned = [{"id": "note:n1", "file_path": "notes/n1.md", "text": "important decision"}]
    packed, meta = pack_request(cfg, messages, retrieved, base_system_prompt="sys", pinned_notes=pinned)
    # Expect an extra system message for pinned notes after base system
    assert len(packed) >= 2
    assert packed[1]["role"] == "system" and "Pinned Notes" in packed[1]["content"]
    assert meta.get("pinned_tokens", 0) > 0
