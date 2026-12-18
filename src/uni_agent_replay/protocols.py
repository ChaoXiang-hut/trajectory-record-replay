"""Request structure summaries that match replay requests to recorded exchanges.

A summary deliberately ignores the *content* of tool results: a replayed
sandbox may produce observations that differ textually from the recorded ones
(timestamps, directory listings, ...) while the conversation structure stays
identical. Everything else -- roles, user/system content, assistant tool
calls, tool schemas, model name, stream flag, other request fields -- is part
of the digest, so any structural divergence fails closed.

Anything the summarizer cannot understand falls back to an opaque digest over
the raw body, which fails closed at match time when bytes differ.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .canonical import digest_value, sha256_bytes

CHAT_COMPLETIONS_PATH = "/chat/completions"


@dataclass(frozen=True)
class RequestSummary:
    kind: str
    digest: str
    model: str | None
    stream: bool | None


def summarize_request(method: str, path: str, body: bytes, content_type: str | None) -> RequestSummary:
    if method == "GET" or not body:
        return RequestSummary("http-v1", digest_value({"method": method, "path": path}), None, None)
    parsed = _load_json(body)
    if (
        isinstance(parsed, dict)
        and path == CHAT_COMPLETIONS_PATH
        and isinstance(parsed.get("messages"), list)
        and all(isinstance(message, dict) for message in parsed["messages"])
    ):
        return _summarize_openai_chat(method, path, parsed)
    return _opaque(method, path, body)


def _opaque(method: str, path: str, body: bytes) -> RequestSummary:
    return RequestSummary(
        "opaque-v1", digest_value({"method": method, "path": path, "body_sha256": sha256_bytes(body)}), None, None
    )


def _summarize_openai_chat(method: str, path: str, body: dict) -> RequestSummary:
    messages = [_normalize_message(m) for m in body["messages"]]
    digest = digest_value(
        {
            "method": method,
            "path": path,
            "messages": messages,
            "tools": body.get("tools"),
            "other": {k: v for k, v in body.items() if k not in ("messages", "tools")},
        }
    )
    model = body.get("model")
    stream = body.get("stream")
    return RequestSummary(
        "openai-chat-v1",
        digest,
        model if isinstance(model, str) else None,
        stream if isinstance(stream, bool) else None,
    )


def _normalize_message(message: dict) -> dict:
    """Reduce one chat message to the parts that must match on replay."""
    role = message.get("role")
    if role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.get("tool_call_id"),
            "name": message.get("name"),
            "content": None,  # sandbox observations may differ; only the shape must match
        }
    if role == "assistant":
        return {"role": "assistant", "content": message.get("content"), "tool_calls": message.get("tool_calls")}
    return {"role": role, "content": message.get("content")}


def _load_json(body: bytes) -> object | None:
    try:
        return json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
