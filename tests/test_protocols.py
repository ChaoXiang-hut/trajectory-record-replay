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


def test_anthropic_tool_result_content_is_ignored() -> None:
    base = {
        "model": "claude-x",
        "system": "be brief",
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {"cmd": "ls"}}],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "OUTPUT"}]},
        ],
    }
    left = summarize_request("POST", "/messages", json.dumps(base).encode(), CT)
    changed = {**base, "messages": base["messages"][:-1] + [{**base["messages"][-1]}]}
    changed["messages"][-1] = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "DIFFERENT OUTPUT"}],
    }
    right = summarize_request("POST", "/messages", json.dumps(changed).encode(), CT)
    assert left.kind == "anthropic-v1"
    assert left.digest == right.digest
    other_user = {**base, "messages": [{"role": "user", "content": "hello"}]}
    assert left.digest != summarize_request("POST", "/messages", json.dumps(other_user).encode(), CT).digest
    assert left.model == "claude-x"


def test_responses_output_content_is_ignored() -> None:
    base = {
        "model": "gpt-x",
        "instructions": "solve it",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": '{"cmd":"ls"}'},
            {"type": "function_call_output", "call_id": "c1", "output": "OUTPUT"},
        ],
    }
    left = summarize_request("POST", "/responses", json.dumps(base).encode(), CT)
    changed = json.loads(json.dumps(base))
    changed["input"][2]["output"] = "DIFFERENT OUTPUT"
    right = summarize_request("POST", "/responses", json.dumps(changed).encode(), CT)
    assert left.kind == "responses-v1"
    assert left.digest == right.digest
    changed["instructions"] = "other instructions"
    assert left.digest != summarize_request("POST", "/responses", json.dumps(changed).encode(), CT).digest


def test_protocol_kinds_do_not_collide() -> None:
    chat = summarize_request("POST", "/chat/completions", _body([{"role": "user", "content": "hi"}]), CT)
    anthropic = summarize_request(
        "POST", "/messages", json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode(), CT
    )
    responses = summarize_request("POST", "/responses", json.dumps({"model": "m", "input": "hi"}).encode(), CT)
    assert {chat.kind, anthropic.kind, responses.kind} == {"openai-chat-v1", "anthropic-v1", "responses-v1"}
