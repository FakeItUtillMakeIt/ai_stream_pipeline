"""Action tools: create a pending start/stop/ack request, never execute it.

These are the only ``request_*`` tools in the registry. Each handler reads the
target's current state, freezes the exact backend payload in the injected
:class:`~agent.actions.ActionStore`, and returns a confirmation card. No write
endpoint is called from this module.
"""

from __future__ import annotations

from typing import Any

from ..backend import BackendError
from ..cards import card
from ..redact import redact_text
from .base import ALL_ROLES, ToolContext, ToolResult, ToolSpec

STATUS_PATH = "/api/v1/pipeline/status"
ALERTS_PATH = "/api/v1/alerts"
ALERT_LOOKUP_LIMIT = 500

START_TOOL = "start_pipeline"
STOP_TOOL = "stop_pipeline"
ACK_TOOL = "ack_alert"

# Mirrored by agent/actions.py; imported here would create a package cycle.
ACK_NOTE_MAX = 200
TARGET_MAX = 128
_DETAIL_MAX = 300

NOOP_MESSAGES = {
    START_TOOL: "管线已在运行，无需重复操作",
    STOP_TOOL: "管线已停止，无需重复操作",
    ACK_TOOL: "告警已是确认状态，无需重复操作",
}


def _target(args: Any, key: str) -> str:
    if not isinstance(args, dict):
        return ""
    value = args.get(key)
    if not isinstance(value, str):
        return ""
    return value.strip()[:TARGET_MAX]


def _note(args: Any) -> str:
    if not isinstance(args, dict):
        return ""
    value = args.get("note")
    if not isinstance(value, str):
        return ""
    return value.strip()[:ACK_NOTE_MAX]


def _error(message: str) -> ToolResult:
    return ToolResult(data={"error": message})


def _noop(tool: str, target: str) -> ToolResult:
    message = NOOP_MESSAGES[tool]
    data = {
        "status": "noop",
        "tool": tool,
        "target": target,
        "message": message,
    }
    title = {
        START_TOOL: f"启动管线 {target}",
        STOP_TOOL: f"停止管线 {target}",
        ACK_TOOL: f"确认告警 {target}",
    }[tool]
    return ToolResult(
        data=data,
        card=card("action_result", f"操作结果：{title}", data),
    )


def _pending_result(action: Any) -> ToolResult:
    # Contract: only this path returns pending_action. _error/_noop create
    # nothing and must never be treated as a confirmation prompt.
    pending = action.public()
    data = {"status": "pending_confirmation", **pending}
    return ToolResult(
        data=data,
        card=card("confirm", action.title, pending),
        pending_action=pending,
    )


async def _create_pipeline_action(
    args: dict, ctx: ToolContext, tool: str
) -> ToolResult:
    target = _target(args, "pipeline_id")
    if not target:
        return _error("需要提供有效的 pipeline_id")
    if ctx.actions is None or not callable(getattr(ctx.actions, "create", None)):
        return _error("操作服务暂不可用")

    try:
        status = await ctx.backend.post_json(
            STATUS_PATH, ctx.token, {"id": target}
        )
    except BackendError as exc:
        if exc.status == 404:
            return _error(f"管线不存在或已被删除：{target}")
        return _error("无法读取管线状态，请稍后重试")

    running = status.get("running") if isinstance(status, dict) else None
    if not isinstance(running, bool):
        return _error("无法读取管线状态，请稍后重试")
    if (tool == START_TOOL and running) or (tool == STOP_TOOL and not running):
        return _noop(tool, target)

    if tool == START_TOOL:
        title = f"启动管线 {target}"
        detail = "当前已停止；启动后将恢复推流与分析"
    else:
        title = f"停止管线 {target}"
        detail = "当前运行中；停止后将中断推流与分析"

    action = ctx.actions.create(
        session_id=ctx.session.session_id,
        token_hash=ctx.session.token_hash,
        role=ctx.role,
        tool=tool,
        target=target,
        title=title,
        detail=detail,
        args={"id": target},
        request_id=getattr(ctx, "request_id", ""),
    )
    return _pending_result(action)


async def _request_start_pipeline(args: dict, ctx: ToolContext) -> ToolResult:
    return await _create_pipeline_action(args, ctx, START_TOOL)


async def _request_stop_pipeline(args: dict, ctx: ToolContext) -> ToolResult:
    return await _create_pipeline_action(args, ctx, STOP_TOOL)


async def _request_ack_alert(args: dict, ctx: ToolContext) -> ToolResult:
    target = _target(args, "uid")
    if not target:
        return _error("需要提供有效的告警 uid")
    if ctx.actions is None or not callable(getattr(ctx.actions, "create", None)):
        return _error("操作服务暂不可用")

    try:
        payload = await ctx.backend.get_json(
            ALERTS_PATH,
            ctx.token,
            params={"limit": ALERT_LOOKUP_LIMIT},
        )
    except BackendError:
        return _error("无法读取告警状态，请稍后重试")

    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return _error("无法读取告警状态，请稍后重试")
    alert = next(
        (
            item
            for item in items
            if isinstance(item, dict) and item.get("uid") == target
        ),
        None,
    )
    if alert is None:
        return _error(f"告警不存在或已失效：{target}")
    if alert.get("proc") == "ack":
        return _noop(ACK_TOOL, target)

    if alert.get("proc") != "new":
        return _error("告警状态已变化，仅能确认未处理的告警")

    alert_type = redact_text(
        alert.get("type") if isinstance(alert.get("type"), str) else ""
    )[:_DETAIL_MAX]
    pipeline = redact_text(
        alert.get("pipeline")
        if isinstance(alert.get("pipeline"), str)
        else ""
    )[:_DETAIL_MAX]
    detail_parts = []
    if alert_type:
        detail_parts.append(f"告警类型 {alert_type}")
    if pipeline:
        detail_parts.append(f"管线 {pipeline}")
    detail = "，".join(detail_parts)
    detail = (detail + "；" if detail else "") + "确认后将标记为已确认"

    note = _note(args)
    action = ctx.actions.create(
        session_id=ctx.session.session_id,
        token_hash=ctx.session.token_hash,
        role=ctx.role,
        tool=ACK_TOOL,
        target=target,
        title=f"确认告警 {target}",
        detail=detail,
        args={"uid": target, "proc": "ack", "expected_proc": "new", "note": note, "by": "agent"},
        request_id=getattr(ctx, "request_id", ""),
    )
    return _pending_result(action)


_PIPELINE_ID_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "pipeline_id": {
            "type": "string",
            "description": "管线 ID",
            "minLength": 1,
            "maxLength": TARGET_MAX,
        }
    },
    "required": ["pipeline_id"],
    "additionalProperties": False,
}

_ACK_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "uid": {
            "type": "string",
            "description": "告警 UID",
            "minLength": 1,
            "maxLength": TARGET_MAX,
        },
        "note": {
            "type": "string",
            "description": "确认备注（可选，最多 200 字）",
            "maxLength": ACK_NOTE_MAX,
        },
    },
    "required": ["uid"],
    "additionalProperties": False,
}

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="request_start_pipeline",
        description=(
            "创建启动指定管线的待确认操作；不会立即执行，用户点击确认后才会启动。"
        ),
        parameters=_PIPELINE_ID_PARAMETERS,
        roles=ALL_ROLES,
        read_only=False,
        handler=_request_start_pipeline,
    ),
    ToolSpec(
        name="request_stop_pipeline",
        description=(
            "创建停止指定管线的待确认操作；不会立即执行，用户点击确认后才会停止。"
        ),
        parameters=_PIPELINE_ID_PARAMETERS,
        roles=ALL_ROLES,
        read_only=False,
        handler=_request_stop_pipeline,
    ),
    ToolSpec(
        name="request_ack_alert",
        description=(
            "创建确认指定告警的待确认操作（可附最多 200 字备注）；"
            "不会立即执行，用户点击确认后才会标记为已确认。"
        ),
        parameters=_ACK_PARAMETERS,
        roles=ALL_ROLES,
        read_only=False,
        handler=_request_ack_alert,
    ),
]
