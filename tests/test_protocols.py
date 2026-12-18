"""Tests for the request summarizer (pure, no uni-agent needed)."""

from __future__ import annotations

import json

from uni_agent_replay.protocols import summarize_request

CT = "application/json"
PATH = "/chat/completions"


def _body(messages: list[dict], **extra: object) -> bytes:
    return json.dumps({"model": "smoke-model", "messages": messages, **extra}).encode("utf-8")


def _tool_message(content: str) -> dict:
    return {"role": "tool", "tool_call_id": "call_1", "name": "shell", "content": content}


def test_tool_result_content_is_ignored() -> None:
    left = summarize_request("POST", PATH, _body([_tool_message("output-a")]), CT)
    right = summarize_request("POST", PATH, _body([_tool_message("output-b")]), CT)
    assert left.kind == "openai-chat-v1"
    assert left.digest == right.digest


def test_user_content_diverges() -> None:
    left = summarize_request("POST", PATH, _body([{"role": "user", "content": "a"}]), CT)
    right = summarize_request("POST", PATH, _body([{"role": "user", "content": "b"}]), CT)
    assert left.digest != right.digest


def test_assistant_tool_calls_are_part_of_the_digest() -> None:
    call_a = {"id": "1", "type": "function", "function": {"name": "shell", "arguments": "{}"}}
    call_b = {"id": "2", "type": "function", "function": {"name": "shell", "arguments": "{}"}}
    left = summarize_request("POST", PATH, _body([{"role": "assistant", "tool_calls": [call_a]}]), CT)
    right = summarize_request("POST", PATH, _body([{"role": "assistant", "tool_calls": [call_b]}]), CT)
    assert left.digest != right.digest


def test_stream_flag_and_model_are_part_of_the_digest() -> None:
    base = summarize_request("POST", PATH, _body([{"role": "user", "content": "hi"}]), CT)
    streamed = summarize_request("POST", PATH, _body([{"role": "user", "content": "hi"}], stream=True), CT)
    other_model = summarize_request(
        "POST", PATH, json.dumps({"model": "other", "messages": [{"role": "user", "content": "hi"}]}).encode(), CT
    )
    assert base.stream is None
    assert streamed.stream is True
    assert base.digest != streamed.digest
    assert base.digest != other_model.digest


def test_get_requests_match_by_path_only() -> None:
    left = summarize_request("GET", "/models", b"", None)
    right = summarize_request("GET", "/models", b"", None)
    other = summarize_request("GET", "/other", b"", None)
    assert left.kind == "http-v1"
    assert left.digest == right.digest
    assert left.digest != other.digest


def test_non_json_bodies_are_opaque() -> None:
    left = summarize_request("POST", "/v1/other", b"raw-a", CT)
    right = summarize_request("POST", "/v1/other", b"raw-b", CT)
    assert left.kind == "opaque-v1"
    assert left.digest != right.digest


def test_malformed_messages_fall_back_to_opaque() -> None:
    """A non-dict message cannot be normalized structurally; fail safe, not crash."""
    body = json.dumps({"model": "m", "messages": ["not-a-dict"]}).encode()
    summary = summarize_request("POST", PATH, body, CT)
    assert summary.kind == "opaque-v1"
    # The opaque digest still distinguishes different malformed bodies.
    other = summarize_request("POST", PATH, json.dumps({"model": "m", "messages": [42]}).encode(), CT)
    assert summary.digest != other.digest
