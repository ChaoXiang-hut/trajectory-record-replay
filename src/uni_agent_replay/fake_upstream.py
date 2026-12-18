"""A scripted, OpenAI-compatible chat endpoint for tests and self-checks.

No real model is involved: responses are picked by conversation turn (the
same signal a deterministic agent produces), so the upstream is fully offline.
"""

from __future__ import annotations

import json
from typing import Any

from aiohttp import web

from .httpapp import AppServer


def chat_response(content: str = "", tool_calls: list[dict] | None = None, model: str = "smoke-model") -> dict:
    """Build a minimal OpenAI chat-completion body."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    finish_reason = "stop"
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
    return {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def sse_body(deltas: list[str], model: str = "smoke-model") -> bytes:
    """Serialize a scripted SSE stream: one delta chunk per entry, then DONE."""
    parts = []
    for text in deltas:
        chunk = {
            "id": "chatcmpl-fake",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
        }
        parts.append(f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n")
    parts.append("data: [DONE]\n\n")
    return "".join(parts).encode("utf-8")


class FakeUpstream(AppServer):
    """Serves scripted completions selected by conversation turn.

    Each turn entry is ``{"kind": "json", "body": {...}}`` (a full completion
    body) or ``{"kind": "sse", "body": bytes}`` (a raw SSE stream); both accept
    an optional ``"status"`` to script error responses and ``"headers"`` for
    response headers. ``{"kind": "echo"}`` returns the received request
    headers as the body (used by forwarding tests). The turn index is
    ``max(0, (len(messages) - 1) // 2)`` and clamped to the script.
    """

    def __init__(self, turns: list[dict[str, Any]]):
        super().__init__(web.Application())
        self._turns = list(turns)
        self.app.router.add_post("/v1/chat/completions", self._handle)
        self.app.router.add_post("/chat/completions", self._handle)

    async def _handle(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except (json.JSONDecodeError, ValueError):
            return web.json_response({"error": {"message": "request body must be JSON"}}, status=400)
        messages = body.get("messages") or []
        turn = max(0, (len(messages) - 1) // 2)
        entry = (
            self._turns[min(turn, len(self._turns) - 1)] if self._turns else {"kind": "json", "body": chat_response()}
        )
        if entry["kind"] == "echo":
            return web.json_response({"headers": dict(request.headers)}, headers=entry.get("headers"))
        if entry["kind"] == "sse":
            return web.Response(body=entry["body"], content_type="text/event-stream", status=entry.get("status", 200))
        return web.json_response(entry["body"], status=entry.get("status", 200), headers=entry.get("headers"))
