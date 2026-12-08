"""Alert detail and history-count tools.

``query_alerts`` reads the recent in-memory detail list (``/api/v1/alerts``,
capped at 100 rows) and is deliberately not used for long-range totals because
the underlying store keeps only the latest 500 records. ``get_alert_stats``
always uses the JSONL-backed ``/api/v1/alerts/history/stats`` aggregate, never
the legacy ``/alerts/stats`` endpoint, so reports are not silently truncated by
the in-memory cap.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from ..cards import card, role_actions
from ..redact import redact_text
from .base import ALL_ROLES, ToolContext, ToolResult, ToolSpec

ALERTS_PATH = "/api/v1/alerts"
HISTORY_STATS_PATH = "/api/v1/alerts/history/stats"

DEFAULT_ALERT_LIMIT = 20
MAX_ALERT_LIMIT = 100
MAX_RANGE_MS = 31 * 86400 * 1000

_ALERT_STATUSES = {"all", "new", "ack", "dismiss", "resolve"}
_CAVEAT = (
    "告警明细来自内存最近 500 条记录；完整区间计数请使用 get_alert_stats。"
)


class _ArgError(ValueError):
    """An invalid tool argument that should become an error tool result."""


def _zone(tz_name: str):
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return timezone.utc


def _today_range_ms(tz_name: str) -> tuple[int, int]:
    """Return [today 00:00, now] in epoch milliseconds for ``tz_name``."""

    zone = _zone(tz_name)
    now = datetime.now(zone)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    from_ms = int(start.timestamp() * 1000)
    to_ms = max(from_ms, int(now.timestamp() * 1000))
    return from_ms, to_ms


def _day_start_ms(value_ms: int, tz_name: str) -> int:
    zone = _zone(tz_name)
    value = datetime.fromtimestamp(value_ms / 1000, zone)
    start = value.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(start.timestamp() * 1000)


def _epoch_ms(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise _ArgError(f"{name} 必须是 epoch 毫秒整数")
    if value <= 0:
        raise _ArgError(f"{name} 必须大于 0")
    return value


def _range_ms(
    args: dict,
    tz_name: str,
    *,
    source: str,
) -> tuple[int, int, list[dict]]:
    """Resolve optional from/to, defaulting to today and capping at 31 days."""

    from_ms = _epoch_ms(args.get("from"), "from")
    to_ms = _epoch_ms(args.get("to"), "to")
    warnings: list[dict] = []

    if from_ms is None and to_ms is None:
        today_from, today_to = _today_range_ms(tz_name)
        return today_from, today_to, warnings
    if from_ms is None:
        from_ms = _day_start_ms(to_ms, tz_name)  # type: ignore[arg-type]
    if to_ms is None:
        to_ms = int(time.time() * 1000)
    if to_ms < from_ms:
        raise _ArgError("to 必须大于等于 from")
    if to_ms - from_ms > MAX_RANGE_MS:
        from_ms = to_ms - MAX_RANGE_MS
        warnings.append(
            {
                "source": source,
                "error": "时间范围超过 31 天，已截取最近 31 天",
            }
        )
    return from_ms, to_ms, warnings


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


def _int_map(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, int] = {}
    for key, item in value.items():
        if (
            isinstance(key, str)
            and isinstance(item, int)
            and not isinstance(item, bool)
        ):
            result[key] = item
    return result


def _normalize_stats(
    payload: Any,
    *,
    from_ms: int,
    to_ms: int,
    warnings: list[dict],
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        warnings.append(
            {"source": HISTORY_STATS_PATH, "error": "invalid stats payload"}
        )
        payload = {}

    raw_total = payload.get("total")
    if isinstance(raw_total, int) and not isinstance(raw_total, bool):
        total = raw_total
    else:
        total = 0
        warnings.append(
            {"source": HISTORY_STATS_PATH, "error": "missing total"}
        )

    raw_days = payload.get("by_day")
    by_day: list[dict[str, Any]] = []
    if isinstance(raw_days, list):
        for raw_day in raw_days:
            if not isinstance(raw_day, dict):
                continue
            date = raw_day.get("date")
            count = raw_day.get("total")
            if (
                isinstance(date, str)
                and isinstance(count, int)
                and not isinstance(count, bool)
            ):
                by_day.append({"date": date, "total": count})

    return {
        "total": total,
        "by_status": _int_map(payload.get("by_status")),
        "by_type": _int_map(payload.get("by_type")),
        "by_pipeline": _int_map(payload.get("by_pipeline")),
        "by_day": by_day,
        "from_ms": from_ms,
        "to_ms": to_ms,
        "truncated": payload.get("truncated") is True,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------


async def _query_alerts(args: dict, ctx: ToolContext) -> ToolResult:
    if not isinstance(args, dict):
        args = {}
    try:
        from_ms, to_ms, warnings = _range_ms(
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
        from_ms, to_ms, warnings = _range_ms(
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
    data = _normalize_stats(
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
