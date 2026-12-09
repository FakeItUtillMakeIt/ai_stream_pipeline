#!/usr/bin/env python3
"""Minimal OpenAI-compatible mock LLM for the Agent end-to-end smoke test.

Standard library only; run standalone:

    python3 agent/tests/e2e/mock_llm.py 18091

Behavior:
- ``GET /health`` is a readiness probe for the smoke script.
- ``POST /v1/chat/completions`` accepts tool schemas like the real gateway.
  The Agent's startup probe (``ping`` tool, "Reply with ok") returns text.
  A "在线态势" user turn asks for ``get_situation``; after the tool result the
  mock returns a final text reply. Anything else gets a generic text reply.

The mock never talks to a real model and has no side effects.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SITUATION_TOOL = "get_situation"
SITUATION_REPLY = "mock situation reply"


def _tool_names(tools: Any) -> set[str]:
    names: set[str] = set()
    if not isinstance(tools, list):
        return names
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            names.add(function["name"])
    return names


def completion_for(body: dict[str, Any]) -> dict[str, Any]:
    """Return one deterministic chat-completion payload for ``body``."""

    messages = body.get("messages")
    if not isinstance(messages, list):
        messages = []
    tools = _tool_names(body.get("tools"))

    has_tool_result = any(
        isinstance(message, dict) and message.get("role") == "tool"
        for message in messages
    )
    last_user = ""
    last_tool = ""
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "user" and not last_user:
            content = message.get("content")
            last_user = content if isinstance(content, str) else ""
        elif role == "tool" and not last_tool:
            content = message.get("content")
            last_tool = content if isinstance(content, str) else ""
        if last_user and last_tool:
            break

    message: dict[str, Any] = {"role": "assistant", "content": "mock reply"}
    finish_reason = "stop"

    if "ping" in tools and last_user.startswith("Reply with ok"):
        message["content"] = "ok"
    elif not has_tool_result and "在线态势" in last_user and SITUATION_TOOL in tools:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_mock_situation",
                    "type": "function",
                    "function": {"name": SITUATION_TOOL, "arguments": "{}"},
                }
            ],
        }
        finish_reason = "tool_calls"
    elif has_tool_result and SITUATION_TOOL in last_tool:
        message["content"] = SITUATION_REPLY

    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _handle(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if self.command == "GET" and self.path == "/health":
            self._send(200, {"ok": True, "mock": True})
            return
        if self.command != "POST" or not self.path.endswith("/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._send(400, {"error": "invalid json"})
            return
        if not isinstance(body, dict):
            self._send(400, {"error": "body must be an object"})
            return
        self._send(200, completion_for(body))

    do_GET = _handle
    do_POST = _handle

    def log_message(self, fmt: str, *args: Any) -> None:  # keep smoke output quiet
        pass


def main(argv: list[str]) -> int:
    port = int(argv[1]) if len(argv) > 1 else 18091
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    print(f"mock LLM listening on 127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
