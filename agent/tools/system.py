"""Situation and system-health read tools.

``get_situation`` aggregates health, the pipeline list, metrics, today's alert
history stats, and the latest alert per pipeline. Today's count always comes
from ``/api/v1/alerts/history/stats`` (the JSONL aggregate), never the legacy
500-record ``/alerts/stats`` endpoint. Optional sources degrade into warnings so
one slow/failing subsystem does not hide the rest of the picture; the pipeline
list itself is required.
"""

from __future__ import annotations

import asyncio
from typing import Any

from ..cards import card, role_actions
from ..ranges import today_range_ms
from ..redact import redact_text
from .base import ALL_ROLES, ToolContext, ToolResult, ToolSpec
from .pipelines import (
    LIST_PATH,
    METRICS_PATH,
    fetch_optional,
    pipeline_overview,
    unpack_optional,
)

HEALTH_PATH = "/health"
HISTORY_STATS_PATH = "/api/v1/alerts/history/stats"
RECENT_ALERTS_PATH = "/api/v1/alerts/recent"

_NUMERIC_SYSTEM_KEYS = (
    "cpu_percent",
    "process_cpu_percent",
    "gpu_util_percent",
    "gpu_memory_mb",
    "gpu_memory_total_mb",
    "memory_mb",
    "memory_total_mb",
    "memory_used_mb",
    "disk_total_gb",
    "disk_used_gb",
    "active_pipelines",
    "uptime_s",
    "cpu_cores",
)


def _health_summary(payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    checks = payload.get("checks")
    if not isinstance(checks, dict):
        checks = {}
    hls = checks.get("mediamtx_hls")
    rtmp = checks.get("mediamtx_rtmp")
    status = payload.get("status")
    mode = payload.get("mode")
    return {
        "status": status.strip() if isinstance(status, str) else None,
        "mode": mode.strip() if isinstance(mode, str) else None,
        "hls": hls if isinstance(hls, bool) else None,
        "rtmp": rtmp if isinstance(rtmp, bool) else None,
    }


def _system_summary(metrics: Any) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        return {}
    system = metrics.get("system")
    if not isinstance(system, dict):
        return {}
    summary: dict[str, Any] = {}
    for key in _NUMERIC_SYSTEM_KEYS:
        value = system.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            summary[key] = value
    device_model = system.get("device_model")
    if isinstance(device_model, str) and device_model.strip():
        summary["device_model"] = device_model.strip()
    return summary


def _resource_trends(metrics: Any) -> dict:
    resources = metrics.get("resources") if isinstance(metrics, dict) else None
    if not isinstance(resources, dict):
        return {}
    rows = []
    warnings = resources.get("warnings")
    for key, label in (("cpu", "CPU"), ("gpu", "GPU"), ("ram", "内存"),
                       ("vram", "显存"), ("disk", "根分区")):
        metric = resources.get(key)
        if not isinstance(metric, dict):
            continue
        row = {"resource": label, "warning": isinstance(warnings, list) and key in warnings}
        for name in ("current", "avg", "peak", "limit", "samples"):
            value = metric.get(name)
            if type(value) in (float, int) and 0 <= value <= 100:
                row[name] = value
        if row.get("samples"):
            rows.append(row)
    return {"resources_5min": rows} if rows else {}


def _encoder_summary(metrics: Any) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        return {}
    encoder = metrics.get("encoder")
    if not isinstance(encoder, dict):
        return {}
    summary: dict[str, Any] = {}
    for key in ("hw_used", "hw_limit"):
        value = encoder.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            summary[key] = value
    unlimited = encoder.get("unlimited")
    if isinstance(unlimited, bool):
        summary["unlimited"] = unlimited
    for key in ("hw_pipelines", "fallback_pipelines"):
        value = encoder.get(key)
        if isinstance(value, list):
            summary[key] = [item for item in value if isinstance(item, str)]
    return summary


def _stats_summary(
    payload: Any,
) -> tuple[int | None, dict[str, int], bool | None]:
    if not isinstance(payload, dict):
        return None, {}, None

    raw_total = payload.get("total")
    total = (
        raw_total
        if isinstance(raw_total, int) and not isinstance(raw_total, bool)
        else None
    )
    raw_status = payload.get("by_status")
    by_status: dict[str, int] = {}
    if isinstance(raw_status, dict):
        for key, value in raw_status.items():
            if (
                isinstance(key, str)
                and isinstance(value, int)
                and not isinstance(value, bool)
            ):
                by_status[key] = value
    raw_truncated = payload.get("truncated")
    truncated = raw_truncated if isinstance(raw_truncated, bool) else None
    return total, by_status, truncated


def _recent_alerts(payload: Any, limit: int = 5) -> list[dict[str, Any]]:
    """Normalize ``/alerts/recent`` (latest per pipeline) to newest first."""

    if not isinstance(payload, dict):
        return []
    items: list[dict[str, Any]] = []
    for pipeline_id, entry in payload.items():
        if (
            not isinstance(pipeline_id, str)
            or not pipeline_id
            or not isinstance(entry, dict)
        ):
            continue
        ts = entry.get("ts")
        if not isinstance(ts, (int, float)) or isinstance(ts, bool):
            continue
        alert_type = entry.get("type")
        level = entry.get("level")
        count24h = entry.get("count24h")
        items.append(
            {
                "pipeline": pipeline_id,
                "ts": ts,
                "type": redact_text(alert_type)
                if isinstance(alert_type, str)
                else "",
                "level": redact_text(level) if isinstance(level, str) else "",
                "count24h": count24h
                if isinstance(count24h, int) and not isinstance(count24h, bool)
                else 0,
            }
        )
    items.sort(key=lambda item: (-item["ts"], item["pipeline"]))
    return items[:limit]


async def _get_situation(args: dict, ctx: ToolContext) -> ToolResult:
    from_ms, to_ms = today_range_ms(ctx.config.tz)
    warnings: list[dict] = []

    results = await asyncio.gather(
        fetch_optional(ctx.backend.get_json(HEALTH_PATH, ctx.token), HEALTH_PATH),
        ctx.backend.get_json(LIST_PATH, ctx.token),
        fetch_optional(
            ctx.backend.get_json(METRICS_PATH, ctx.token), METRICS_PATH
        ),
        fetch_optional(
            ctx.backend.get_json(
                HISTORY_STATS_PATH,
                ctx.token,
                params={"from": from_ms, "to": to_ms},
            ),
            HISTORY_STATS_PATH,
        ),
        fetch_optional(
            ctx.backend.get_json(RECENT_ALERTS_PATH, ctx.token),
            RECENT_ALERTS_PATH,
        ),
        return_exceptions=True,
    )
    health_result, list_result, metrics_result, stats_result, recent_result = results
    if isinstance(list_result, BaseException):
        raise list_result

    health = unpack_optional(health_result, HEALTH_PATH, warnings)
    metrics = unpack_optional(metrics_result, METRICS_PATH, warnings)
    stats = unpack_optional(stats_result, HISTORY_STATS_PATH, warnings)
    recent = unpack_optional(recent_result, RECENT_ALERTS_PATH, warnings)

    overview = pipeline_overview(list_result, metrics, warnings)
    alerts_today, alerts_by_status, truncated = _stats_summary(stats)
    data: dict[str, Any] = {
        **overview,
        "health": _health_summary(health),
        "system": _system_summary(metrics),
        **_resource_trends(metrics),
        "alerts_today": alerts_today,
        "alerts_by_status": alerts_by_status,
        "alerts_truncated": truncated,
        "recent_alerts": _recent_alerts(recent),
        "warnings": warnings,
    }
    return ToolResult(
        data=data,
        card=card("situation", "在线态势", data, role_actions(ctx.role)),
    )


async def _get_system_health(args: dict, ctx: ToolContext) -> ToolResult:
    warnings: list[dict] = []
    results = await asyncio.gather(
        ctx.backend.get_json(HEALTH_PATH, ctx.token),
        fetch_optional(ctx.backend.get_json(METRICS_PATH, ctx.token), METRICS_PATH),
        return_exceptions=True,
    )
    health_result, metrics_result = results
    if isinstance(health_result, BaseException):
        raise health_result
    metrics = unpack_optional(metrics_result, METRICS_PATH, warnings)

    health = _health_summary(health_result) or {}
    data: dict[str, Any] = {
        "status": health.get("status"),
        "mode": health.get("mode"),
        "hls": health.get("hls"),
        "rtmp": health.get("rtmp"),
        "system": _system_summary(metrics),
        **_resource_trends(metrics),
        "encoder": _encoder_summary(metrics),
        "warnings": warnings,
    }
    return ToolResult(
        data=data,
        card=card("health", "系统健康", data, role_actions(ctx.role)),
    )


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="get_situation",
        description=(
            "查看在线态势：运行/停止/异常管线路数、问题管线、CPU/GPU、"
            "HLS/RTMP 健康、今日告警计数和最近告警。"
        ),
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        roles=ALL_ROLES,
        read_only=True,
        handler=_get_situation,
    ),
    ToolSpec(
        name="get_system_health",
        description=(
            "查看后端健康、编码器、近 5 分钟资源均值、峰值、阈值和持续预警。"
        ),
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        roles=ALL_ROLES,
        read_only=True,
        handler=_get_system_health,
    ),
]
