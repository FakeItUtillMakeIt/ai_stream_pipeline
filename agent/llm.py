"""OpenAI-compatible chat-completions client used by the agent loop.

The gateway is expected to support native ``tools``/``tool_calls``. Requests go
to ``POST {AGENT_LLM_BASE_URL}/chat/completions`` with the configured model,
``temperature=0.2``, ``max_tokens`` and timeout. All transport/protocol failures
are normalised to :class:`LLMError`; the API key is never echoed in an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid4, uuid5

import httpx

from . import __version__
from .config import AgentConfig

DEFAULT_TEMPERATURE = 0.2
PROBE_MAX_TOKENS = 64
_ERROR_DETAIL_MAX = 300
_REDACTED = "[redacted]"

_PROBE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ping",
        "description": "Connectivity probe; call only when explicitly asked.",
        "parameters": {"type": "object", "properties": {}},
    },
}


class LLMError(Exception):
    """A failed LLM call with a stable code/status and no secret material."""

    code: str
    message: str
    status: int | None

    def __init__(self, code: str, message: str, status: int | None = None) -> None:
        self.code = code
        self.message = message
        self.status = status
        super().__init__(message)


@dataclass
class ToolCall:
    """One model-requested tool invocation (``arguments`` stays raw JSON text)."""

    id: str
    name: str
    arguments: str


@dataclass
class AssistantTurn:
    """One assistant message: final text and/or tool calls to execute.

    ``usage`` is the token usage of this specific completion. Carrying it on
    the turn (instead of only on ``LLMClient.last_usage``) keeps attribution
    correct when one client instance serves concurrent requests.
    """

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] | None = None


def _redact(text: str, secret: str) -> str:
    if secret:
        text = text.replace(secret, _REDACTED)
    return text[:_ERROR_DETAIL_MAX]


class LLMClient:
    """Small async client for an OpenAI-compatible ``/chat/completions`` API."""

    def __init__(
        self,
        config: AgentConfig,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.base_url = config.llm_base_url.rstrip("/")
        self._transport = transport
        #: Token usage of the most recent successful ``chat`` call.
        self.last_usage: dict[str, Any] = {}
        self.last_probe_error: str | None = None

    async def chat(
        self, messages: list[dict], tools: list[dict], *, session_id: str | None = None
    ) -> AssistantTurn:
        """Run one model turn and parse content/tool calls/usage."""

        if not self.config.llm_configured:
            raise LLMError(
                "llm_unconfigured",
                "LLM is not configured (base URL, API key, or model missing)",
            )

        self.last_usage = {}
        body: dict[str, Any] = {
            "model": self.config.llm_model,
            "messages": messages,
            "temperature": DEFAULT_TEMPERATURE,
            "max_tokens": self.config.max_tokens,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        payload = await self._post(body, session_id=session_id)
        usage = payload.get("usage")
        if isinstance(usage, dict):
            self.last_usage = {
                key: value
                for key, value in usage.items()
                if isinstance(key, str)
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            }
        turn = self._parse_turn(payload)
        turn.usage = dict(self.last_usage)
        return turn

    async def probe_tools(self) -> bool:
        """Send a tiny tool schema; ``True`` iff the gateway accepts tools.

        Any configuration, HTTP, transport, or protocol failure means the model
        is not usable for tool calling and returns ``False``.
        """

        self.last_probe_error = None
        if not self.config.llm_configured:
            return False
        body: dict[str, Any] = {
            "model": self.config.llm_model,
            "messages": [
                {
                    "role": "user",
                    "content": "Reply with ok. Do not call any tool.",
                }
            ],
            "tools": [_PROBE_TOOL],
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": min(PROBE_MAX_TOKENS, self.config.max_tokens),
        }
        try:
            payload = await self._post(body)
            self._parse_turn(payload)
        except LLMError as exc:
            # Only a diagnostic category may reach the public health endpoint.
            if exc.status in (400, 401, 402, 403, 404, 422, 429):
                self.last_probe_error = f"http_{exc.status}"
            elif exc.status and 500 <= exc.status < 600:
                self.last_probe_error = "gateway_error"
            elif exc.code in ("timeout", "llm_unreachable", "bad_json", "bad_response"):
                self.last_probe_error = exc.code
            return False
        except Exception:
            return False
        return True

    async def _post(
        self, body: dict[str, Any], *, session_id: str | None = None
    ) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.llm_api_key}",
            "Content-Type": "application/json",
        }
        endpoint = urlsplit(url)
        if endpoint.hostname == "opencode.ai" and endpoint.path.startswith("/inference/go/"):
            # Keep routing stable across turns without exposing the local session ID.
            # Standalone probes have no conversation and get their own routing ID.
            routing_id = uuid5(NAMESPACE_URL, f"sevnce-agent:{session_id}") if session_id else uuid4()
            headers["x-opencode-session"] = str(routing_id)
            headers["User-Agent"] = f"sevnce-ai-pipe-agent/{__version__}"
        try:
            async with httpx.AsyncClient(
                timeout=self.config.llm_timeout_s,
                transport=self._transport,
            ) as client:
                response = await client.post(url, json=body, headers=headers)
        except httpx.TimeoutException:
            raise LLMError(
                "timeout",
                f"LLM request timed out after {self.config.llm_timeout_s:g}s",
            ) from None
        except httpx.HTTPError:
            raise LLMError("llm_unreachable", "LLM request failed") from None

        if not response.is_success:
            detail = _redact(response.text.strip(), self.config.llm_api_key)
            message = f"LLM 请求失败（HTTP {response.status_code}）"
            if detail:
                message = f"{message}: {detail}"
            raise LLMError(
                f"http_{response.status_code}",
                message,
                status=response.status_code,
            )

        try:
            payload: Any = response.json()
        except ValueError:
            raise LLMError("bad_json", "LLM returned invalid JSON") from None
        if not isinstance(payload, dict):
            raise LLMError("bad_json", "LLM returned a non-object JSON payload")
        return payload

    def _parse_turn(self, payload: dict[str, Any]) -> AssistantTurn:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("bad_response", "LLM response has no choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise LLMError("bad_response", "LLM choice is not an object")
        message = first.get("message")
        if not isinstance(message, dict):
            raise LLMError("bad_response", "LLM message is not an object")

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise LLMError("bad_response", "LLM content is not text")

        raw_calls = message.get("tool_calls")
        if raw_calls is None:
            raw_calls = []
        if not isinstance(raw_calls, list):
            raise LLMError("bad_response", "LLM tool_calls is not a list")

        calls: list[ToolCall] = []
        for index, item in enumerate(raw_calls):
            if not isinstance(item, dict):
                raise LLMError("bad_response", "LLM tool call is not an object")
            function = item.get("function")
            if not isinstance(function, dict):
                raise LLMError("bad_response", "LLM tool call has no function")
            name = function.get("name")
            if not isinstance(name, str) or not name.strip():
                raise LLMError("bad_response", "LLM tool call has no name")

            arguments = function.get("arguments")
            if isinstance(arguments, str):
                raw_arguments = arguments
            elif isinstance(arguments, dict):
                raw_arguments = json.dumps(arguments, ensure_ascii=False)
            elif arguments is None:
                raw_arguments = "{}"
            else:
                raise LLMError(
                    "bad_response", "LLM tool call arguments are not JSON text"
                )

            call_id = item.get("id")
            if not isinstance(call_id, str) or not call_id:
                call_id = f"call_{index}"
            calls.append(
                ToolCall(
                    id=call_id,
                    name=name.strip(),
                    arguments=raw_arguments,
                )
            )

        return AssistantTurn(content=content, tool_calls=calls)
