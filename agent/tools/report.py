"""Alert-report tool.

``build_alert_report`` is a thin wrapper over :func:`agent.reporting.build_report`:
it resolves the time range (today in ``AGENT_TZ`` by default, at most 31 days),
validates the grouping, and wraps the authoritative data in a ``report`` card.
All numbers come from ``/api/v1/alerts/history/stats``; failures are explicit
and never fall back to the 500-record in-memory list or legacy stats endpoint.
"""

from __future__ import annotations

from typing import Any

from ..backend import BackendError
from ..cards import card, role_actions
from ..ranges import RangeError, resolve_range
from ..redact import redact_text
from ..reporting import (
    DEFAULT_GROUP_BY,
    GROUP_BY_VALUES,
    HISTORY_STATS_PATH,
    ReportRequest,
    build_report,
)
from .base import ALL_ROLES, ToolContext, ToolResult, ToolSpec


def _optional_pipeline_id(args: dict) -> str | None:
    value = args.get("pipeline_id")
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


async def _build_alert_report(args: dict, ctx: ToolContext) -> ToolResult:
    if not isinstance(args, dict):
        args = {}
    try:
        from_ms, to_ms, warnings = resolve_range(
            args, ctx.config.tz, source=HISTORY_STATS_PATH
        )
    except RangeError as exc:
        return ToolResult(data={"error": str(exc)})

    pipeline_id = _optional_pipeline_id(args)
    raw_group_by = args.get("group_by")
    if isinstance(raw_group_by, str) and raw_group_by.strip():
        group_by = raw_group_by.strip().lower()
    else:
        group_by = DEFAULT_GROUP_BY
    if group_by not in GROUP_BY_VALUES:
        return ToolResult(
            data={"error": "group_by 必须是 status|type|pipeline|day"}
        )

    request = ReportRequest(
        from_ms=from_ms,
        to_ms=to_ms,
        pipeline_id=pipeline_id,
        group_by=group_by,
    )
    try:
        data = await build_report(
            ctx.backend,
            ctx.token,
            ctx.role,
            request,
            tz=ctx.config.tz,
            warnings=warnings,
        )
    except ValueError as exc:
        return ToolResult(data={"error": str(exc)})
    except BackendError as exc:
        return ToolResult(
            data={
                "error": (
                    "无法获取告警历史统计："
                    f"{redact_text(exc.message)}"
                )
            }
        )

    return ToolResult(
        data=data,
        card=card(
            "report",
            "告警统计报告",
            data,
            role_actions(ctx.role, pipeline_id),
        ),
    )


_RANGE_PROPERTIES: dict[str, Any] = {
    "from": {
        "type": "integer",
        "description": "起始时间（epoch 毫秒），默认今天 00:00",
    },
    "to": {
        "type": "integer",
        "description": "结束时间（epoch 毫秒），默认当前时间",
    },
}

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="build_alert_report",
        description=(
            "生成指定时间范围的告警统计报告：总数、处理状态、类型、管线、"
            "按天趋势和保留期内证据链接。总数来自历史 JSONL 聚合端点，"
            "不受内存 500 条限制；范围默认今天，最多 31 天。"
        ),
        parameters={
            "type": "object",
            "properties": {
                **_RANGE_PROPERTIES,
                "pipeline_id": {
                    "type": "string",
                    "description": "管线 ID；指定后附带该管线证据链接",
                    "minLength": 1,
                },
                "group_by": {
                    "type": "string",
                    "description": "主要分组维度",
                    "enum": list(GROUP_BY_VALUES),
                    "default": DEFAULT_GROUP_BY,
                },
            },
            "additionalProperties": False,
        },
        roles=ALL_ROLES,
        read_only=True,
        handler=_build_alert_report,
    ),
]
