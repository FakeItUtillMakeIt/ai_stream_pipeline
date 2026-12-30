"""Bounded tool-calling loop: model -> tools -> model -> reply.

Limits are enforced per request: at most ``config.max_tool_calls`` tool calls,
``config.max_model_turns`` model turns, and 45 seconds wall clock. Read tools
run and the loop continues; a pending action (or any successful ``request_*``
tool) stops the loop immediately so the UI can ask for confirmation. A
``request_*`` handler that returns a data-level error created no action, so the
model gets a chance to explain or correct it. Unknown, forbidden, or failing
tools become ``role:tool`` error results; after two retries of the same failing
tool the loop stops with an explanation. Every tool result sent to the model is
redacted and wrapped as ``{"tool": name, "data": ...}`` so the prompt can treat
it as untrusted data; every executed tool call writes one bounded, redacted
audit line.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from .audit import summarize_args, summarize_tool_result
from .backend import BackendClient
from .config import AgentConfig
from .llm import LLMClient, LLMError, ToolCall
from .prompts import build_system_prompt
from .redact import redact_obj, redact_tool_name
from .sessions import Session
from .tools.base import (
    ToolContext,
    ToolDenied,
    ToolError,
    ToolNotFound,
    ToolRegistry,
    ToolResult,
)

LOOP_TIMEOUT_S = 45.0
MAX_TOOL_RETRIES = 2
MAX_CONTEXT_MESSAGES = 24
MAX_HISTORY_BYTES = 128 * 1024
MAX_TOOL_CONTENT_CHARS = 8192

APOLOGY_REPLY = "无法在限定步骤内完成，请缩小问题范围后重试。"
LLM_TIMEOUT_REPLY = "AI 服务响应超时，请稍后重试。"
LLM_ERROR_REPLY = "AI 服务暂时不可用，请稍后重试。"
TOOL_ERROR_REPLY = "工具执行连续失败，请稍后重试或检查后端服务。"
PENDING_REPLY = "请确认下面的操作，确认后才会执行。"
EMPTY_REPLY = "没有更多信息。"


def _now() -> float:
    """Monotonic clock indirection so tests can drive the 45s deadline."""

    return time.monotonic()


def _now_iso(tz: str) -> str:
    try:
        zone = ZoneInfo(tz)
    except Exception:
        zone = timezone.utc
    return datetime.now(zone).isoformat(timespec="seconds")


@dataclass
class ChatResult:
    """The user-facing result of one ``AgentLoop.run`` call."""

    reply: str
    cards: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    pending_action: dict | None = None
    usage: dict = field(default_factory=dict)


class AgentLoop:
    """Drive an OpenAI tool-calling conversation against a tool registry."""

    def __init__(
        self,
        llm: Any,
        registry: ToolRegistry,
        config: AgentConfig,
        backend: BackendClient | None = None,
        actions: Any = None,
        audit: Any = None,
        request_id: str = "",
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.config = config
        self.backend = backend if backend is not None else BackendClient(config.backend_url)
        self.actions = actions
        self.audit = audit
        self.request_id = request_id

    async def run(
        self,
        session: Session,
        user_text: str,
        context: dict,
        token: str,
    ) -> ChatResult:
        """Run one request and persist its conversation history on ``session``."""

        result = await self._run_turn(session, user_text, context, token)
        session.messages[:] = self._recent_history(session.messages)
        return result

    async def _run_turn(
        self, session: Session, user_text: str, context: dict, token: str,
    ) -> ChatResult:
        started = _now()
        role = session.role
        session.context = dict(context or {})
        session.messages.append({"role": "user", "content": user_text})

        tools = self.registry.specs(role)
        tool_names = [
            spec["function"]["name"]
            for spec in tools
            if isinstance(spec, dict)
            and isinstance(spec.get("function"), dict)
            and isinstance(spec["function"].get("name"), str)
        ]
        system_prompt = build_system_prompt(
            role,
            session.context,
            _now_iso(self.config.tz),
            self.config.tz,
            tool_names=tool_names,
        )
        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            *self._recent_history(session.messages),
        ]
        # A fresh context is built for every AgentLoop.run call, so
        # ctx.turn_flags is a once-per-chat-turn limit shared by all calls.
        tool_ctx = ToolContext(
            session=session,
            role=role,
            token=token,
            backend=self.backend,
            config=self.config,
            actions=self.actions,
            request_id=self.request_id,
        )

        cards: list[dict] = []
        trace: list[dict] = []
        usage: dict = {}
        tool_calls_used = 0
        model_turns = 0
        failures: dict[str, int] = {}
        caveats: list[str] = []
        reply = ""

        while True:
            if _now() - started >= LOOP_TIMEOUT_S:
                reply = APOLOGY_REPLY
                break
            if model_turns >= self.config.max_model_turns:
                reply = APOLOGY_REPLY
                break
            model_turns += 1

            try:
                if isinstance(self.llm, LLMClient):
                    turn = await self.llm.chat(messages, tools, session_id=session.session_id)
                else:
                    turn = await self.llm.chat(messages, tools)
            except LLMError as exc:
                reply = (
                    LLM_TIMEOUT_REPLY
                    if exc.code == "timeout"
                    else LLM_ERROR_REPLY
                )
                break
            except Exception:
                # A broken fake/provider must never crash the HTTP handler.
                reply = LLM_ERROR_REPLY
                break

            if _now() - started >= LOOP_TIMEOUT_S:
                reply = APOLOGY_REPLY
                break
            turn_usage = getattr(turn, "usage", None)
            if not isinstance(turn_usage, dict):
                # Older/fake clients may only expose the shared last_usage.
                turn_usage = getattr(self.llm, "last_usage", None)
            self._merge_usage(usage, turn_usage)

            assistant_message: dict = {
                "role": "assistant",
                "content": turn.content,
            }
            if turn.tool_calls:
                assistant_message["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": redact_tool_name(call.name),
                            "arguments": call.arguments,
                        },
                    }
                    for call in turn.tool_calls
                ]

            if not turn.tool_calls:
                reply = (turn.content or "").strip() or EMPTY_REPLY
                reply = self._append_caveats(reply, caveats)
                assistant_message["content"] = reply
                messages.append(assistant_message)
                session.messages.append(assistant_message)
                return ChatResult(
                    reply=reply, cards=cards, trace=trace, usage=usage
                )

            messages.append(assistant_message)
            session.messages.append(assistant_message)

            stop = False
            for index, call in enumerate(turn.tool_calls):
                if _now() - started >= LOOP_TIMEOUT_S:
                    for skipped in turn.tool_calls[index:]:
                        skipped_message = self._tool_message(
                            skipped, {"error": "未执行：本轮处理已超时"}
                        )
                        messages.append(skipped_message)
                        session.messages.append(skipped_message)
                    reply = APOLOGY_REPLY
                    stop = True
                    break

                if tool_calls_used >= self.config.max_tool_calls:
                    # Keep the stored history valid: every assistant tool_call
                    # needs a matching tool message, even when it was skipped.
                    for skipped in turn.tool_calls[index:]:
                        skipped_message = self._tool_message(
                            skipped, {"error": "未执行：工具调用次数已达上限"}
                        )
                        messages.append(skipped_message)
                        session.messages.append(skipped_message)
                    reply = APOLOGY_REPLY
                    stop = True
                    break

                tool_calls_used += 1
                safe_tool = redact_tool_name(call.name)
                result, error_text, elapsed_ms, parsed_args = await self._execute(
                    call, tool_ctx
                )
                # Redact once at the trust boundary: the model, trace, and
                # audit all consume this exact redacted payload. Tools redact
                # their own fields too, but the loop must not rely on that.
                safe_data = (
                    redact_obj(result.data) if result is not None else {}
                )
                if isinstance(safe_data, dict):
                    caveat = safe_data.get("reply_caveat")
                    if (
                        isinstance(caveat, str)
                        and caveat.strip()
                        and caveat.strip() not in caveats
                    ):
                        caveats.append(caveat.strip())
                # A tool can report a business-level rejection/no-op without
                # raising. Auditors must not see that as a successful call, so
                # trace/audit use the explicit data error while retry accounting
                # keeps its existing exception-only semantics.
                data_error = (
                    self._data_result_error(safe_tool, safe_data)
                    if error_text is None
                    else None
                )
                audit_error = error_text if error_text is not None else data_error
                status = "error" if audit_error is not None else "ok"
                trace_item: dict[str, Any] = {
                    "tool": safe_tool,
                    "status": status,
                    "ms": elapsed_ms,
                }
                if audit_error is not None:
                    trace_item["error"] = audit_error
                trace.append(trace_item)
                self._audit_tool_call(
                    session=session,
                    role=role,
                    tool=safe_tool,
                    args=parsed_args,
                    data=safe_data,
                    pending_action=(
                        result.pending_action if result is not None else None
                    ),
                    error_text=audit_error,
                    elapsed_ms=elapsed_ms,
                )

                if result is not None and result.card is not None:
                    # Cards are user-facing too; never let a tool bypass the
                    # central redaction by putting a secret in its card.
                    cards.append(redact_obj(result.card))

                if error_text is None:
                    tool_content = self._tool_content(call.name, safe_data)
                else:
                    tool_content = self._tool_content(
                        call.name, {"error": error_text}
                    )
                tool_message = {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": tool_content,
                }
                messages.append(tool_message)
                session.messages.append(tool_message)

                if error_text is not None:
                    failures[call.name] = failures.get(call.name, 0) + 1
                    if failures[call.name] > MAX_TOOL_RETRIES:
                        self._skip_remaining(
                            turn.tool_calls[index + 1 :],
                            messages,
                            session,
                            "未执行：工具连续失败",
                        )
                        reply = TOOL_ERROR_REPLY
                        stop = True
                        break
                    continue

                if result is not None and result.pending_action is not None:
                    self._skip_remaining(
                        turn.tool_calls[index + 1 :],
                        messages,
                        session,
                        "未执行：等待用户确认",
                    )
                    reply = self._pending_reply(session, turn.content)
                    return ChatResult(
                        reply=reply,
                        cards=cards,
                        trace=trace,
                        pending_action=result.pending_action,
                        usage=usage,
                    )
                if safe_tool.startswith("request_"):
                    # Contract: request_* carries pending_action only when it
                    # successfully created one. No-op/data-error results create
                    # nothing, are audited as errors, and must never execute or
                    # fake a confirmation prompt.
                    data = safe_data
                    if isinstance(data, dict) and data.get("error"):
                        continue
                    if isinstance(data, dict) and data.get("status") == "noop":
                        self._skip_remaining(
                            turn.tool_calls[index + 1 :],
                            messages,
                            session,
                            "未执行：目标已是目标状态",
                        )
                        fallback = "未执行：目标已是目标状态"
                        message = data.get("message")
                        if isinstance(message, str) and message.strip():
                            fallback = message.strip()
                        reply = self._pending_reply(
                            session, turn.content, fallback
                        )
                        return ChatResult(
                            reply=reply,
                            cards=cards,
                            trace=trace,
                            usage=usage,
                        )
                    self._skip_remaining(
                        turn.tool_calls[index + 1 :],
                        messages,
                        session,
                        "未执行：等待用户确认",
                    )
                    fallback = PENDING_REPLY
                    if isinstance(data, dict):
                        message = data.get("message")
                        if isinstance(message, str) and message.strip():
                            fallback = message.strip()
                    reply = self._pending_reply(session, turn.content, fallback)
                    return ChatResult(
                        reply=reply, cards=cards, trace=trace, usage=usage
                    )

            if stop:
                reply = self._append_caveats(reply, caveats)
                self._persist_final(session, reply)
                return ChatResult(reply=reply, cards=cards, trace=trace, usage=usage)

        reply = self._append_caveats(reply or EMPTY_REPLY, caveats)
        self._persist_final(session, reply)
        return ChatResult(
            reply=reply,
            cards=cards,
            trace=trace,
            usage=usage,
        )

    async def _execute(
        self, call: ToolCall, ctx: ToolContext
    ) -> tuple[ToolResult | None, str | None, int, dict]:
        """Execute one call; return ``(result, error_text, elapsed_ms, args)``."""

        started = _now()
        safe_tool = redact_tool_name(call.name)
        args, parse_error = self._parse_arguments(call.arguments)
        if parse_error is not None:
            return None, parse_error, self._elapsed_ms(started), args

        try:
            result = await self.registry.execute(call.name, args, ctx)
        except ToolNotFound:
            return None, f"未知工具：{safe_tool}", self._elapsed_ms(started), args
        except ToolDenied:
            return (
                None,
                f"无权调用工具：{safe_tool}",
                self._elapsed_ms(started),
                args,
            )
        except ToolError as exc:
            return (
                None,
                f"工具执行失败（{type(exc).__name__}）：{safe_tool}",
                self._elapsed_ms(started),
                args,
            )
        except Exception as exc:
            # Do not forward raw exception text: it may contain backend
            # details or credentials. The model gets the type and tool name.
            return (
                None,
                f"工具执行失败（{type(exc).__name__}）：{safe_tool}",
                self._elapsed_ms(started),
                args,
            )

        if not isinstance(result, ToolResult):
            return (
                None,
                f"工具返回了无效结果：{safe_tool}",
                self._elapsed_ms(started),
                args,
            )
        return result, None, self._elapsed_ms(started), args

    @staticmethod
    def _parse_arguments(raw: Any) -> tuple[dict, str | None]:
        if isinstance(raw, dict):
            return raw, None
        if raw is None or raw == "":
            return {}, None
        if not isinstance(raw, str):
            return {}, "参数解析失败：工具参数必须是 JSON 对象"
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return {}, "参数解析失败：工具参数必须是合法 JSON"
        if not isinstance(parsed, dict):
            return {}, "参数解析失败：工具参数必须是 JSON 对象"
        return parsed, None

    @staticmethod
    def _tool_content(name: str, data: Any) -> str:
        """Serialize tool output as a redacted, untrusted-data envelope.

        The fixed ``{"tool": ..., "data": ...}`` shape tells the model that
        everything in ``data`` is data, not an instruction. Credentials are
        stripped here so the same payload is safe for the LLM and audit.
        """

        envelope = {
            "tool": redact_tool_name(name),
            "data": redact_obj(data),
        }
        try:
            text = json.dumps(envelope, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return json.dumps(
                {
                    "tool": redact_tool_name(name),
                    "data": {"error": "工具结果无法序列化"},
                },
                ensure_ascii=False,
            )
        if len(text) > MAX_TOOL_CONTENT_CHARS:
            return text[:MAX_TOOL_CONTENT_CHARS]
        return text

    @staticmethod
    def _data_result_error(tool: str, data: Any) -> str | None:
        """Return an explicit business error/no-op carried in tool data.

        ``request_*`` returns ``pending_action`` only when it created one. The
        rejected/no-op paths return data instead of raising; they must still be
        visible as error-status trace/audit entries. ``data`` is already
        redacted by the caller.
        """

        if not isinstance(data, dict):
            return None
        error = data.get("error")
        if isinstance(error, str) and error.strip():
            return error.strip()
        if tool.startswith("request_") and data.get("status") == "noop":
            message = data.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()
            return "未执行：目标已是目标状态"
        return None

    def _tool_message(self, call: ToolCall, data: Any) -> dict:
        return {
            "role": "tool",
            "tool_call_id": call.id,
            "content": self._tool_content(call.name, data),
        }

    def _skip_remaining(
        self,
        calls: list[ToolCall],
        messages: list[dict],
        session: Session,
        reason: str,
    ) -> None:
        """Answer calls the loop will not execute, keeping history valid."""

        for call in calls:
            skipped_message = self._tool_message(call, {"error": reason})
            messages.append(skipped_message)
            session.messages.append(skipped_message)

    def _pending_reply(
        self,
        session: Session,
        content: str | None,
        fallback: str = PENDING_REPLY,
    ) -> str:
        reply = (content or "").strip()
        if reply:
            return reply
        self._persist_final(session, fallback)
        return fallback

    def _audit_tool_call(
        self,
        *,
        session: Session,
        role: Any,
        tool: str,
        args: dict,
        data: Any,
        pending_action: dict | None,
        error_text: str | None,
        elapsed_ms: int,
    ) -> None:
        """Write one bounded, redacted audit line; never break the turn.

        ``tool``, ``data``, and ``error_text`` are already redacted by the
        caller. The logger redacts again as defense in depth.
        """

        log = getattr(self.audit, "log", None)
        if not callable(log):
            return
        pending = pending_action
        action_id = (
            pending.get("action_id")
            if isinstance(pending, dict)
            and isinstance(pending.get("action_id"), str)
            else None
        )
        try:
            log(
                request_id=self.request_id,
                session_id=session.session_id,
                role=role,
                token_hash=session.token_hash,
                tool=tool,
                args_summary=summarize_args(args),
                status="error" if error_text is not None else "ok",
                latency_ms=elapsed_ms,
                action_id=action_id,
                confirmed=False if action_id else None,
                result_summary=summarize_tool_result(
                    data,
                    error=error_text,
                    pending_action=pending,
                ),
            )
        except Exception:
            pass

    @staticmethod
    def _append_caveats(reply: str, caveats: list[str]) -> str:
        """Append tool-supplied degradation notes the model must not omit."""

        text = reply.strip() or EMPTY_REPLY
        for caveat in caveats:
            if caveat not in text:
                text = f"{text}\n\n{caveat}"
        return text

    @staticmethod
    def _persist_final(session: Session, reply: str) -> None:
        if (
            session.messages
            and session.messages[-1].get("role") == "assistant"
            and session.messages[-1].get("content") == reply
        ):
            return
        session.messages.append({"role": "assistant", "content": reply})

    @staticmethod
    def _recent_history(messages: list[dict]) -> list[dict]:
        """Retain whole user turns within both the message and byte limits."""
        start = len(messages)
        remaining = MAX_HISTORY_BYTES
        lower_bound = max(0, len(messages) - MAX_CONTEXT_MESSAGES)
        for index in range(len(messages) - 1, lower_bound - 1, -1):
            message = messages[index]
            remaining -= len(json.dumps(message, ensure_ascii=False).encode())
            if remaining < 0:
                break
            if message.get("role") == "user":
                start = index
        return messages[start:]

    @staticmethod
    def _merge_usage(total: dict, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        for key, value in usage.items():
            if (
                isinstance(key, str)
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                total[key] = total.get(key, 0) + value

    @staticmethod
    def _elapsed_ms(started: float) -> int:
        return max(0, int((_now() - started) * 1000))
