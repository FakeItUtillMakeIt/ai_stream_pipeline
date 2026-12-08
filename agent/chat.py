"""``POST /agent/chat`` orchestration.

The route ties together the pieces built by earlier tasks: bearer-token role
resolution, token-bound sessions, the per-session rate limit, the read-tool
loop, and a hard wall-clock deadline. Sessions are mutated only while holding a
per-session lock, so concurrent requests for one session cannot interleave
their message history. A timed-out request is rolled back and returns a
``request_timeout`` error before any pending action can escape.
"""

from __future__ import annotations

import asyncio
import re
import secrets
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .auth import Role, hash_token, resolve_role
from .loop import LOOP_TIMEOUT_S, AgentLoop
from .sessions import Session

#: Hard request budget for model/tool work; matches the loop's documented 45s.
CHAT_DEADLINE_S = LOOP_TIMEOUT_S
#: Per-session request cap (sliding one-minute window).
RATE_LIMIT_MAX = 20
RATE_LIMIT_WINDOW_S = 60.0
#: App-wide cap on turns simultaneously inside the LLM/tool loop.
CONCURRENCY_LIMIT = 4
#: Input bound from the design (4k characters).
MAX_MESSAGE_CHARS = 4000

_RETRY_MESSAGE = "请求过于频繁，请稍后重试。"
_CONCURRENCY_MESSAGE = "当前请求过多，请稍后重试。"
_TIMEOUT_MESSAGE = "AI 请求处理超时，请稍后重试。"
_MODEL_ERROR_MESSAGE = "AI 服务暂时不可用，请稍后重试。"
_INVALID_SESSION_MESSAGE = "会话不存在或已过期，请开始新对话。"
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


class ChatContext(BaseModel):
    """The UI page the user is looking at when asking a question."""

    view: str
    pipeline_id: str | None = None
    alert_uid: str | None = None


class ChatRequest(BaseModel):
    """One chat turn; ``session_id`` is required only for follow-up turns."""

    session_id: str | None = None
    message: str
    context: ChatContext


def error_response(
    status_code: int,
    code: str,
    message: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Return the uniform ``{"error":{"code","message"}}`` envelope."""

    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
        headers=headers,
    )


def _now() -> float:
    return time.monotonic()


def _new_request_id() -> str:
    return "r_" + secrets.token_hex(12)


def _request_id(request: Request) -> str:
    """Correlate with the C++ proxy's ``X-Request-Id`` when it is safe."""

    incoming = request.headers.get("x-request-id", "").strip()
    if incoming and _REQUEST_ID_RE.fullmatch(incoming):
        return incoming
    return _new_request_id()


def _bearer_token(request: Request) -> str | None:
    header = request.headers.get("authorization")
    if not header:
        return None
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    token = token.strip()
    return token or None


async def _acquire_concurrency_slot(
    semaphore: asyncio.Semaphore, timeout: float
) -> bool:
    """Wait at most ``timeout`` for an app-wide turn slot.

    ``Semaphore.acquire`` is cancellation-safe: when ``wait_for`` cancels a
    queued waiter no permit is consumed, so callers only call ``release`` when
    this helper returns ``True``.
    """

    if timeout <= 0:
        return False
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=timeout)
    except asyncio.TimeoutError:
        return False
    return True


class SessionRateLimiter:
    """Sliding-window limiter, one independent bucket per session id."""

    def __init__(
        self,
        limit: int = RATE_LIMIT_MAX,
        window_s: float = RATE_LIMIT_WINDOW_S,
        clock: Callable[[], float] = _now,
    ) -> None:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if window_s <= 0:
            raise ValueError("window_s must be > 0")
        self.limit = limit
        self.window_s = window_s
        self._clock = clock
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, float]:
        """Record one hit; return ``(allowed, retry_after_seconds)``."""

        now = self._clock()
        cutoff = now - self.window_s
        with self._lock:
            # Bound stale buckets: a long-lived process can see many session
            # ids over time, but only recently active buckets matter.
            if len(self._events) > 512:
                stale = [
                    stale_key
                    for stale_key, events in self._events.items()
                    if not events or events[-1] <= cutoff
                ]
                for stale_key in stale:
                    self._events.pop(stale_key, None)

            events = self._events.setdefault(key, deque())
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                retry_after = max(0.0, self.window_s - (now - events[0]))
                return False, retry_after
            events.append(now)
            return True, 0.0


class _LockEntry:
    __slots__ = ("lock", "users")

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.users = 0


class SessionLocks:
    """Keyed async locks that disappear once no waiter/holder remains."""

    def __init__(self) -> None:
        self._guard = asyncio.Lock()
        self._entries: dict[str, _LockEntry] = {}

    @asynccontextmanager
    async def hold(self, key: str) -> AsyncIterator[None]:
        async with self._guard:
            entry = self._entries.get(key)
            if entry is None:
                entry = _LockEntry()
                self._entries[key] = entry
            entry.users += 1
        try:
            async with entry.lock:
                yield
        finally:
            async with self._guard:
                entry.users -= 1
                if entry.users == 0 and self._entries.get(key) is entry:
                    del self._entries[key]


def _restore_session(
    session: Session, messages: list[dict], context: dict
) -> None:
    """Undo the partial turn left behind by a timeout/unexpected failure."""

    session.messages[:] = messages
    session.context.clear()
    session.context.update(context)


router = APIRouter()


@router.post("/agent/chat")
async def chat(request: Request, payload: ChatRequest):
    state = request.app.state
    config = state.config
    deadline = _now() + CHAT_DEADLINE_S

    token = _bearer_token(request)
    if token is None:
        return error_response(401, "unauthorized", "需要 dev 或 impl 角色")

    role: Role | None = await resolve_role(state.backend, token)
    if role is None:
        return error_response(401, "unauthorized", "登录已失效，请重新登录")
    if not config.enabled:
        return error_response(403, "agent_disabled", "AI 助手未启用")

    message = payload.message.strip()
    if not message:
        return error_response(400, "invalid_request", "消息不能为空")
    if len(message) > MAX_MESSAGE_CHARS:
        return error_response(
            400,
            "invalid_request",
            f"消息不能超过 {MAX_MESSAGE_CHARS} 字",
        )
    if not config.llm_configured:
        return error_response(503, "model_error", "AI 模型未配置，请联系管理员")

    token_hash = hash_token(token)
    if payload.session_id is not None:
        # A client-supplied id is never upgraded into a fresh session: unknown,
        # foreign, or expired ids fail closed with 403.
        session = state.sessions.get(payload.session_id, token_hash)
        if session is None:
            return error_response(403, "invalid_session", _INVALID_SESSION_MESSAGE)
    else:
        session = state.sessions.get_or_create(None, token_hash, role)

    allowed, retry_after = state.rate_limiter.check(session.session_id)
    if not allowed:
        return error_response(
            429,
            "rate_limited",
            _RETRY_MESSAGE,
            headers={"Retry-After": str(max(1, int(retry_after + 0.999)))},
        )

    request_id = _request_id(request)

    async with state.session_locks.hold(session.session_id):
        # The session may have expired while this request waited for the lock.
        live = state.sessions.get(session.session_id, token_hash)
        if live is None:
            return error_response(403, "invalid_session", _INVALID_SESSION_MESSAGE)
        session = live
        # Re-read the role on the lock-owned session; a cached role may have
        # been refreshed by a concurrent request.
        session.role = role

        snapshot_messages = list(session.messages)
        snapshot_context = dict(session.context)
        remaining = deadline - _now()
        if remaining <= 0:
            return error_response(503, "request_timeout", _TIMEOUT_MESSAGE)

        if not await _acquire_concurrency_slot(state.concurrency, remaining):
            return error_response(
                429,
                "concurrency_limited",
                _CONCURRENCY_MESSAGE,
                headers={"Retry-After": "1"},
            )

        try:
            try:
                llm = state.llm_factory()
            except Exception:
                return error_response(503, "model_error", _MODEL_ERROR_MESSAGE)
            if llm is None or not hasattr(llm, "chat"):
                return error_response(503, "model_error", _MODEL_ERROR_MESSAGE)

            loop = AgentLoop(
                llm=llm,
                registry=state.registry,
                config=config,
                backend=state.backend,
                actions=state.actions,
            )

            remaining = deadline - _now()
            if remaining <= 0:
                return error_response(503, "request_timeout", _TIMEOUT_MESSAGE)

            try:
                result = await asyncio.wait_for(
                    loop.run(
                        session,
                        message,
                        payload.context.model_dump(),
                        token,
                    ),
                    timeout=remaining,
                )
            except asyncio.TimeoutError:
                _restore_session(session, snapshot_messages, snapshot_context)
                return error_response(503, "request_timeout", _TIMEOUT_MESSAGE)
            except Exception:
                _restore_session(session, snapshot_messages, snapshot_context)
                return error_response(502, "model_error", _MODEL_ERROR_MESSAGE)
        finally:
            # Covers success, model/factory errors, timeouts, and cancellation.
            state.concurrency.release()

    return {
        "session_id": session.session_id,
        "request_id": request_id,
        "reply": result.reply,
        "cards": result.cards,
        "pending_action": result.pending_action,
        "trace": result.trace,
        "usage": result.usage,
    }


__all__ = [
    "CHAT_DEADLINE_S",
    "CONCURRENCY_LIMIT",
    "MAX_MESSAGE_CHARS",
    "RATE_LIMIT_MAX",
    "RATE_LIMIT_WINDOW_S",
    "ChatContext",
    "ChatRequest",
    "SessionLocks",
    "SessionRateLimiter",
    "chat",
    "error_response",
    "router",
]
