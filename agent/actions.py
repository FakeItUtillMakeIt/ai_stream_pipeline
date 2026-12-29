"""Two-phase pending actions and the ``POST /agent/confirm`` route.

Chat tools can only *request* a start, stop, or alert acknowledgement: they
freeze the exact backend payload in a :class:`PendingAction` and return it to
the UI. Nothing in the chat loop can call a write endpoint. Only this module's
confirm route can execute an action, after re-validating the session, token
hash, role, expiry, single-use status, and the frozen payload.

Actions expire after 120 seconds, are single-use, and are bound to one session,
one token hash, and one role. Parameters are copied at creation time and the
confirm request has no tool/args fields at all.
"""

from __future__ import annotations

import asyncio
import copy
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from .audit import summarize_action_result, summarize_args
from .auth import Role, hash_token, resolve_role
from .backend import BackendError
from .cards import card
from .chat import _bearer_token, _request_id, error_response

PENDING_TTL_S = 120.0
ACK_NOTE_MAX = 200
TARGET_MAX = 128
#: Executed/cancelled actions stay queryable this long so duplicate confirms
#: within the idempotency window can return the original result.
IDEMPOTENCY_RETENTION_S = 300.0
MAX_ACTIONS = 256
ALERT_LOOKUP_LIMIT = 500

START_TOOL = "start_pipeline"
STOP_TOOL = "stop_pipeline"
ACK_TOOL = "ack_alert"

# Mirrored by agent/tools/actions.py (kept as a cycle-free duplicate there).
ACTION_PATHS: dict[str, str] = {
    START_TOOL: "/api/v1/pipeline/start",
    STOP_TOOL: "/api/v1/pipeline/stop",
    ACK_TOOL: "/api/v1/alerts/ack",
}

STATUS_PATH = "/api/v1/pipeline/status"
ALERTS_PATH = "/api/v1/alerts"

SUCCESS_MESSAGES = {
    START_TOOL: "已发送启动指令",
    STOP_TOOL: "已发送停止指令",
    ACK_TOOL: "已确认告警",
}
NOOP_MESSAGES = {
    START_TOOL: "管线已在运行，无需重复操作",
    STOP_TOOL: "管线已停止，无需重复操作",
    ACK_TOOL: "告警已是确认状态，无需重复操作",
}

_STATUS_FINISHED = frozenset({"ok", "failed", "noop"})


class ActionError(Exception):
    """A safe, client-mappable confirmation failure."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 409,
        action: PendingAction | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.status_code = status_code
        self.action = action
        super().__init__(f"{code}: {message}")


@dataclass
class PendingAction:
    """One frozen, single-use write proposal.

    ``args`` is the exact payload that will be POSTed after confirmation; the
    confirm endpoint never accepts replacements. ``request_id`` ties the action
    to the chat turn that created it so a timeout can cancel any orphan.
    """

    action_id: str
    session_id: str
    token_hash: str
    role: Role
    tool: str
    target: str
    title: str
    detail: str
    args: dict[str, Any]
    created_at: float
    expires_at: float
    status: str = "pending"
    result: dict[str, Any] | None = None
    request_id: str = ""

    def public(self) -> dict[str, Any]:
        """Return the UI/chat ``pending_action`` shape (expiry in epoch ms)."""

        return {
            "action_id": self.action_id,
            "tool": self.tool,
            "target": self.target,
            "title": self.title,
            "detail": self.detail,
            "expires_at": int(self.expires_at * 1000),
        }


def _friendly_backend_error(exc: BackendError) -> str:
    """Map backend failures to stable text; never echo raw backend bodies."""

    if exc.status == 404:
        return "目标不存在或已被删除"
    if exc.status in {401, 403}:
        return "没有权限执行该操作"
    if exc.status == 409:
        return "状态已变化，请刷新后重新检查"
    if exc.status == 429:
        return "请求过于频繁，请稍后重试"
    if exc.status >= 500:
        return "后端服务暂不可用，请稍后重试"
    return "执行失败，请稍后重试"


class ActionStore:
    """In-memory pending-action state machine."""

    def __init__(
        self,
        ttl_s: float = PENDING_TTL_S,
        *,
        clock: Callable[[], float] = time.time,
        max_actions: int = MAX_ACTIONS,
    ) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be > 0")
        if max_actions < 1:
            raise ValueError("max_actions must be >= 1")
        self.ttl_s = float(ttl_s)
        self.max_actions = max_actions
        self._clock = clock
        self._actions: OrderedDict[str, PendingAction] = OrderedDict()
        self._lock = threading.RLock()

    # -- creation / lookup --------------------------------------------------

    def create(
        self,
        *,
        session_id: str,
        token_hash: str,
        role: Role,
        tool: str,
        target: str,
        title: str,
        detail: str,
        args: dict[str, Any],
        request_id: str = "",
    ) -> PendingAction:
        """Freeze one action; unsupported tools and targets are rejected."""

        if tool not in ACTION_PATHS:
            raise ValueError(f"unsupported action tool: {tool}")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("target must be a non-empty string")
        target = target.strip()
        if len(target) > TARGET_MAX:
            raise ValueError("target is too long")
        if not isinstance(args, dict):
            raise TypeError("args must be a dict")

        now = self._clock()
        action_id = "act_" + secrets.token_urlsafe(24)
        action = PendingAction(
            action_id=action_id,
            session_id=session_id,
            token_hash=token_hash,
            role=role,
            tool=tool,
            target=target,
            title=title,
            detail=detail,
            args=copy.deepcopy(args),
            created_at=now,
            expires_at=now + self.ttl_s,
            status="pending",
            result=None,
            request_id=request_id,
        )
        with self._lock:
            self._prune(now)
            self._actions[action_id] = action
            while len(self._actions) > self.max_actions:
                self._actions.popitem(last=False)
        return action

    def get(self, action_id: str) -> PendingAction | None:
        """Return the stored action (including finished/expired ones)."""

        with self._lock:
            return self._actions.get(action_id)

    # -- confirmation / cancellation ---------------------------------------

    def cancel(
        self,
        action_id: str,
        *,
        session_id: str,
        token_hash: str,
        role: Role,
    ) -> PendingAction:
        """Cancel a pending action without executing it (idempotent)."""

        now = self._clock()
        with self._lock:
            action = self._require(action_id)
            self._check_binding(
                action,
                session_id=session_id,
                token_hash=token_hash,
                role=role,
            )
            self._check_expiry(action, now)
            if action.status == "cancelled":
                return action
            if action.status == "executing":
                raise ActionError(
                    "action_in_progress",
                    "操作正在执行，请稍后刷新",
                    409,
                    action,
                )
            if action.status in _STATUS_FINISHED:
                raise ActionError(
                    "action_already_used",
                    "操作已执行，不能取消",
                    409,
                    action,
                )
            action.status = "cancelled"
            action.result = {
                "status": "cancelled",
                "message": "已取消操作",
            }
            return action

    async def confirm(
        self,
        action_id: str,
        *,
        session_id: str,
        token_hash: str,
        role: Role,
        backend: Any,
        token: str,
        on_execute: Callable[[PendingAction], bool] | None = None,
    ) -> PendingAction:
        """Validate and execute one pending action exactly once.

        ``on_execute`` runs after all binding/expiry checks but before the
        backend write; it is the caller's pre-execution audit-intent hook. A
        false return (or an exception) fails closed: the action returns to
        ``pending`` and no write is attempted. Repeated confirmation returns
        the original result while the action is retained, without calling the
        backend again.
        """

        now = self._clock()
        with self._lock:
            action = self._require(action_id)
            self._check_binding(
                action,
                session_id=session_id,
                token_hash=token_hash,
                role=role,
            )
            self._check_expiry(action, now)
            if action.status in _STATUS_FINISHED:
                return action
            if action.status == "cancelled":
                raise ActionError(
                    "action_cancelled",
                    "操作已取消，请重新发起",
                    409,
                    action,
                )
            if action.status == "executing":
                raise ActionError(
                    "action_in_progress",
                    "操作正在执行，请稍后刷新",
                    409,
                    action,
                )
            action.status = "executing"

        if on_execute is not None:
            try:
                intent_ok = bool(on_execute(action))
            except Exception:
                intent_ok = False
            if not intent_ok:
                # The write must never be attempted without a durable
                # pre-execution audit record.
                with self._lock:
                    action.status = "pending"
                    action.result = None
                raise ActionError(
                    "audit_failed",
                    "审计记录失败，操作未执行，请修复审计目录后重试",
                    503,
                    action,
                )

        try:
            status, result = await self._execute(action, backend, token)
        except asyncio.CancelledError:
            with self._lock:
                action.status = "failed"
                action.result = {
                    "status": "failed",
                    "message": "执行中断，请检查目标当前状态",
                }
            raise
        except BackendError as exc:
            status = "failed"
            result = {
                "status": "failed",
                "message": _friendly_backend_error(exc),
            }
        except Exception:
            status = "failed"
            result = {
                "status": "failed",
                "message": "执行失败，请稍后重试",
            }

        with self._lock:
            action.status = status
            action.result = result
        return action

    def cancel_request(self, request_id: str, session_id: str) -> int:
        """Cancel still-pending actions created by one failed chat turn."""

        if not request_id:
            return 0
        count = 0
        with self._lock:
            for action in self._actions.values():
                if (
                    action.request_id == request_id
                    and action.session_id == session_id
                    and action.status == "pending"
                ):
                    action.status = "cancelled"
                    action.result = {
                        "status": "cancelled",
                        "message": "本轮请求已中断，操作已取消",
                    }
                    count += 1
        return count

    # -- execution ----------------------------------------------------------

    async def _execute(
        self,
        action: PendingAction,
        backend: Any,
        token: str,
    ) -> tuple[str, dict[str, Any]]:
        """Recheck target state, then call the frozen write payload if needed."""

        if action.tool in {START_TOOL, STOP_TOOL}:
            try:
                status_payload = await backend.post_json(
                    STATUS_PATH, token, {"id": action.target}
                )
            except BackendError as exc:
                return "failed", {
                    "status": "failed",
                    "message": "无法确认目标当前状态，未执行操作"
                    + ("" if exc.status != 404 else "：目标不存在"),
                }
            running = (
                status_payload.get("running")
                if isinstance(status_payload, dict)
                else None
            )
            if not isinstance(running, bool):
                return "failed", {
                    "status": "failed",
                    "message": "无法确认目标当前状态，未执行操作",
                }
            want_running = action.tool == START_TOOL
            if running is want_running:
                return "noop", {
                    "status": "noop",
                    "message": NOOP_MESSAGES[action.tool],
                }
        else:
            try:
                alerts = await backend.get_json(
                    ALERTS_PATH,
                    token,
                    params={"limit": ALERT_LOOKUP_LIMIT},
                )
            except BackendError:
                return "failed", {
                    "status": "failed",
                    "message": "无法确认告警当前状态，未执行操作",
                }
            items = alerts.get("items") if isinstance(alerts, dict) else None
            if not isinstance(items, list):
                return "failed", {
                    "status": "failed",
                    "message": "无法确认告警当前状态，未执行操作",
                }
            alert = next(
                (
                    item
                    for item in items
                    if isinstance(item, dict)
                    and item.get("uid") == action.target
                ),
                None,
            )
            if alert is None:
                return "failed", {
                    "status": "failed",
                    "message": "告警不存在或已失效",
                }
            if alert.get("proc") == "ack":
                return "noop", {
                    "status": "noop",
                    "message": NOOP_MESSAGES[action.tool],
                }

            if alert.get("proc") != "new":
                return "failed", {
                    "status": "failed",
                    "message": "告警状态已变化，已保留现有处理结果",
                }

        payload = copy.deepcopy(action.args)
        await backend.post_json(ACTION_PATHS[action.tool], token, payload)
        message = SUCCESS_MESSAGES[action.tool]
        return "ok", {"status": "ok", "message": message}

    # -- internals ----------------------------------------------------------

    def _require(self, action_id: str) -> PendingAction:
        action = self._actions.get(action_id)
        if action is None:
            raise ActionError(
                "action_not_found",
                "操作不存在或已被处理",
                404,
            )
        return action

    @staticmethod
    def _check_binding(
        action: PendingAction,
        *,
        session_id: str,
        token_hash: str,
        role: Role,
    ) -> None:
        if (
            action.session_id != session_id
            or action.token_hash != token_hash
            or action.role != role
        ):
            raise ActionError(
                "action_forbidden",
                "该操作不属于当前会话或角色",
                403,
                action,
            )

    @staticmethod
    def _check_expiry(action: PendingAction, now: float) -> None:
        if action.status == "expired":
            raise ActionError(
                "action_expired",
                "操作已过期，请重新发起",
                409,
                action,
            )
        if action.status == "pending" and now >= action.expires_at:
            action.status = "expired"
            action.result = {
                "status": "expired",
                "message": "操作已过期，请重新发起",
            }
            raise ActionError(
                "action_expired",
                "操作已过期，请重新发起",
                409,
                action,
            )

    def _prune(self, now: float) -> None:
        stale = [
            action_id
            for action_id, action in self._actions.items()
            if now > action.expires_at + IDEMPOTENCY_RETENTION_S
        ]
        for action_id in stale:
            self._actions.pop(action_id, None)


class ConfirmRequest(BaseModel):
    """The only accepted confirmation inputs; tool/args are not fields."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=128)
    action_id: str = Field(min_length=1, max_length=128)
    approve: bool


router = APIRouter()


def _audit_confirm(
    state: Any,
    *,
    request_id: str,
    session_id: str,
    role: Role,
    token_hash: str,
    action: PendingAction | None,
    action_id: str,
    confirmed: bool,
    status: str,
    latency_ms: int = 0,
    result_summary: str = "",
) -> bool:
    """Write one confirm audit line; return whether it was persisted."""

    audit = getattr(state, "audit", None)
    log = getattr(audit, "log", None)
    if not callable(log):
        return False
    try:
        line = log(
            request_id=request_id,
            session_id=session_id,
            role=role,
            token_hash=token_hash,
            tool=action.tool if action is not None else "agent.confirm",
            args_summary=summarize_args(action.args) if action is not None else "",
            status=status,
            latency_ms=latency_ms,
            action_id=action.action_id if action is not None else action_id,
            confirmed=confirmed,
            result_summary=result_summary,
        )
    except Exception:
        # Auditing must never turn a safe rejection into a crash.
        return False
    return line is not None


def _action_card(action: PendingAction) -> dict[str, Any]:
    result = action.result or {}
    message = result.get("message")
    if not isinstance(message, str) or not message:
        message = SUCCESS_MESSAGES.get(action.tool, "")
        if action.status == "cancelled":
            message = "已取消操作"
    data = {
        "action_id": action.action_id,
        "tool": action.tool,
        "target": action.target,
        "status": action.status,
        "message": message,
    }
    return card("action_result", f"操作结果：{action.title}", data)


@router.post("/agent/confirm")
async def confirm(request: Request, payload: ConfirmRequest):
    """Execute or cancel one pending action after all binding checks pass."""

    state = request.app.state
    config = state.config
    token = _bearer_token(request)
    if token is None:
        return error_response(401, "unauthorized", "需要 dev 或 impl 角色")

    role: Role | None = await resolve_role(state.backend, token)
    if role is None:
        return error_response(401, "unauthorized", "登录已失效，请重新登录")
    if not config.enabled:
        return error_response(403, "agent_disabled", "AI 助手未启用")

    token_hash = hash_token(token)
    request_id = _request_id(request)
    session = state.sessions.get(payload.session_id, token_hash)
    if session is None:
        _audit_confirm(
            state,
            request_id=request_id,
            session_id=payload.session_id,
            role=role,
            token_hash=token_hash,
            action=None,
            action_id=payload.action_id,
            confirmed=payload.approve,
            status="invalid_session",
            result_summary="invalid_session",
        )
        return error_response(403, "invalid_session", "会话不存在或已过期，请开始新对话。")

    actions = state.actions
    if actions is None or not callable(getattr(actions, "get", None)):
        return error_response(503, "action_unavailable", "操作服务暂不可用")

    action = actions.get(payload.action_id)
    started = time.monotonic()

    def _audit_intent(pending: PendingAction) -> bool:
        """Persist the pre-execution record; failure blocks the backend write."""

        return _audit_confirm(
            state,
            request_id=request_id,
            session_id=payload.session_id,
            role=role,
            token_hash=token_hash,
            action=pending,
            action_id=pending.action_id,
            confirmed=True,
            status="intent",
            latency_ms=0,
            result_summary="pre_execution",
        )

    try:
        if payload.approve:
            action = await actions.confirm(
                payload.action_id,
                session_id=payload.session_id,
                token_hash=token_hash,
                role=role,
                backend=state.backend,
                token=token,
                on_execute=_audit_intent,
            )
        else:
            action = actions.cancel(
                payload.action_id,
                session_id=payload.session_id,
                token_hash=token_hash,
                role=role,
            )
    except ActionError as exc:
        latency = max(0, int((time.monotonic() - started) * 1000))
        _audit_confirm(
            state,
            request_id=request_id,
            session_id=payload.session_id,
            role=role,
            token_hash=token_hash,
            action=exc.action,
            action_id=payload.action_id,
            confirmed=payload.approve,
            status=exc.code,
            latency_ms=latency,
            result_summary=exc.code,
        )
        return error_response(exc.status_code, exc.code, exc.message)

    latency = max(0, int((time.monotonic() - started) * 1000))
    result = action.result if isinstance(action.result, dict) else {}
    message = result.get("message")
    if not isinstance(message, str) or not message:
        if action.status == "cancelled":
            message = "已取消操作"
        else:
            message = SUCCESS_MESSAGES.get(action.tool, "操作已处理")
    _audit_confirm(
        state,
        request_id=request_id,
        session_id=payload.session_id,
        role=role,
        token_hash=token_hash,
        action=action,
        action_id=action.action_id,
        confirmed=payload.approve,
        status=action.status,
        latency_ms=latency,
        result_summary=summarize_action_result(result) or message,
    )

    ok = action.status in {"ok", "noop", "cancelled"}
    return {"ok": ok, "card": _action_card(action), "message": message}


__all__ = [
    "ACK_NOTE_MAX",
    "ACK_TOOL",
    "ACTION_PATHS",
    "MAX_ACTIONS",
    "PENDING_TTL_S",
    "START_TOOL",
    "STOP_TOOL",
    "ActionError",
    "ActionStore",
    "ConfirmRequest",
    "PendingAction",
    "confirm",
    "router",
]
