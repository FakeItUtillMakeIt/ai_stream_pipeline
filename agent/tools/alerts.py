"""Alert detail and history-count tools.

``query_alerts`` reads the recent in-memory detail list (``/api/v1/alerts``,
capped at 100 rows) and is deliberately not used for long-range totals because
the underlying store keeps only the latest 500 records. ``get_alert_stats``
always uses the JSONL-backed ``/api/v1/alerts/history/stats`` aggregate, never
the legacy ``/alerts/stats`` endpoint, so reports are not silently truncated by
the in-memory cap.
"""

from __future__ import annotations

from typing import Any

from ..cards import card, role_actions
from ..ranges import RangeError as _ArgError, resolve_range
from ..redact import redact_text
from ..reporting import HISTORY_STATS_PATH, normalize_history_stats
from .base import ALL_ROLES, ToolContext, ToolResult, ToolSpec

ALERTS_PATH = "/api/v1/alerts"

DEFAULT_ALERT_LIMIT = 20
MAX_ALERT_LIMIT = 100

_ALERT_STATUSES = {"all", "new", "ack", "dismiss", "resolve"}
_CAVEAT = (
    "告警明细来自内存最近 500 条记录；完整区间计数请使用 get_alert_stats。"
)


def _optional_pipeline_id(args: dict) -> str | None:
    value = args.get("pipeline_id")
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _bounded_limit(args: dict, default: int, maximum: int) -> int:
    value = args.get("limit")
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return max(1, min(value, maximum))


def _text(value: Any, *, max_length: int | None = None) -> str:
    if not isinstance(value, str):
        return ""
    text = redact_text(value.strip())
    if max_length is not None:
        text = text[:max_length]
    return text


def _normalize_alert(item: Any) -> dict | None:
    """Keep only explicit, safe alert fields; never forward the raw record."""

    if not isinstance(item, dict):
        return None
    alert = item.get("alert")
    if not isinstance(alert, dict):
        alert = {}

    raw_type = item.get("type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        raw_type = alert.get("alert_type_name")
    raw_description = item.get("description")
    if not isinstance(raw_description, str) or not raw_description.strip():
        raw_description = alert.get("description")

    post_gate = item.get("post_gate")
    decision = ""
    confidence: float | None = None
    if isinstance(post_gate, dict):
        raw_decision = post_gate.get("decision")
        decision = _text(raw_decision)
        raw_confidence = post_gate.get("confidence")
        if isinstance(raw_confidence, (int, float)) and not isinstance(
            raw_confidence, bool
        ):
            confidence = float(raw_confidence)

    ts = item.get("ts")
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        ts = 0
    proc = _text(item.get("proc")) or "new"
    snapshot = item.get("snapshot")
    if not snapshot:
        snapshot = alert.get("snapshot")
    event_clip = item.get("event_clip")

    return {
        "uid": _text(item.get("uid")),
        "pipeline": _text(item.get("pipeline")),
        "ts": ts,
        "type": _text(raw_type),
        "level": _text(item.get("level")),
        "description": _text(raw_description, max_length=500),
        "proc": proc,
        "decision": decision,
        "confidence": confidence,
        "has_evidence": bool(snapshot or event_clip),
    }


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------


async def _query_alerts(args: dict, ctx: ToolContext) -> ToolResult:
    if not isinstance(args, dict):
        args = {}
    try:
        from_ms, to_ms, warnings = resolve_range(
            args, ctx.config.tz, source=ALERTS_PATH
        )
    except _ArgError as exc:
        return ToolResult(data={"error": str(exc)})

    status = args.get("status")
    if isinstance(status, str) and status.strip():
        status = status.strip().lower()
        if status not in _ALERT_STATUSES:
            return ToolResult(
                data={"error": "status 必须是 all|new|ack|dismiss|resolve"}
            )
    else:
        status = None

    pipeline_id = _optional_pipeline_id(args)
    alert_type = args.get("alert_type")
    alert_type = alert_type.strip() if isinstance(alert_type, str) else ""
    limit = _bounded_limit(args, DEFAULT_ALERT_LIMIT, MAX_ALERT_LIMIT)

    params: dict[str, Any] = {"from": from_ms, "to": to_ms, "limit": limit}
    if pipeline_id:
        params["pipeline"] = pipeline_id
    if alert_type:
        params["type"] = alert_type
    if status:
        params["proc"] = status

    payload = await ctx.backend.get_json(ALERTS_PATH, ctx.token, params=params)
    raw_items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(raw_items, list):
        warnings.append({"source": ALERTS_PATH, "error": "missing items"})
        raw_items = []

    items: list[dict] = []
    for raw_item in raw_items:
        item = _normalize_alert(raw_item)
        if item is not None:
            items.append(item)

    raw_total = payload.get("total") if isinstance(payload, dict) else None
    if isinstance(raw_total, int) and not isinstance(raw_total, bool):
        total = raw_total
    else:
        total = len(items)

    data: dict[str, Any] = {
        "items": items,
        "total": total,
        "returned": len(items),
        "limit": limit,
        "from_ms": from_ms,
        "to_ms": to_ms,
        "has_more": total > len(items),
        "caveat": _CAVEAT,
        "warnings": warnings,
    }
    return ToolResult(
        data=data,
        card=card("alerts", "最近告警", data, role_actions(ctx.role)),
    )


async def _get_alert_stats(args: dict, ctx: ToolContext) -> ToolResult:
    if not isinstance(args, dict):
        args = {}
    try:
        from_ms, to_ms, warnings = resolve_range(
            args, ctx.config.tz, source=HISTORY_STATS_PATH
        )
    except _ArgError as exc:
        return ToolResult(data={"error": str(exc)})

    params: dict[str, Any] = {"from": from_ms, "to": to_ms}
    pipeline_id = _optional_pipeline_id(args)
    if pipeline_id:
        params["pipeline"] = pipeline_id

    payload = await ctx.backend.get_json(
        HISTORY_STATS_PATH, ctx.token, params=params
    )
    data = normalize_history_stats(
        payload, from_ms=from_ms, to_ms=to_ms, warnings=warnings
    )
    return ToolResult(
        data=data,
        card=card("alert_stats", "告警统计", data, role_actions(ctx.role)),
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
        name="query_alerts",
        description=(
            "查询最近告警明细（默认今天，最多 100 条），可按管线、告警类型、"
            "处理状态和时间过滤；仅用于最近明细，完整计数请用 get_alert_stats。"
        ),
        parameters={
            "type": "object",
            "properties": {
                **_RANGE_PROPERTIES,
                "pipeline_id": {
                    "type": "string",
                    "description": "管线 ID",
                    "minLength": 1,
                },
                "alert_type": {
                    "type": "string",
                    "description": "告警类型，例如 person_intrusion",
                    "minLength": 1,
                },
                "status": {
                    "type": "string",
                    "description": "处理状态",
                    "enum": sorted(_ALERT_STATUSES),
                },
                "limit": {
                    "type": "integer",
                    "description": "返回条数（默认 20，最多 100）",
                    "minimum": 1,
                    "maximum": MAX_ALERT_LIMIT,
                    "default": DEFAULT_ALERT_LIMIT,
                },
            },
            "additionalProperties": False,
        },
        roles=ALL_ROLES,
        read_only=True,
        handler=_query_alerts,
    ),
    ToolSpec(
        name="get_alert_stats",
        description=(
            "统计指定时间范围的告警数量、处理状态、类型、管线和按天趋势；"
            "使用历史 JSONL 聚合端点，不受内存 500 条限制，范围最多 31 天。"
        ),
        parameters={
            "type": "object",
            "properties": {
                **_RANGE_PROPERTIES,
                "pipeline_id": {
                    "type": "string",
                    "description": "管线 ID",
                    "minLength": 1,
                },
            },
            "additionalProperties": False,
        },
        roles=ALL_ROLES,
        read_only=True,
        handler=_get_alert_stats,
    ),
]
