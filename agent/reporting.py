"""Authoritative alert-report aggregation.

Report totals come only from the JSONL-backed
``/api/v1/alerts/history/stats`` endpoint. There is deliberately no fallback
to the legacy ``/alerts/stats`` aggregate or the 500-record in-memory alert
list; a history failure propagates so the caller can report it explicitly.

Evidence links are decoration on top of the aggregate: the report queries at
most :data:`REPORT_EVIDENCE_LIMIT` files for the requested pipeline and marks
``evidence_expired`` when the evidence tool saw expired files or when the
report range starts before the server-reported retention cutoff.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .auth import Role
from .backend import BackendClient, BackendError
from .config import DEFAULT_TZ
from .ranges import MAX_RANGE_MS, zone
from .redact import redact_text
from .tools.evidence import EVIDENCE_PATH, fetch_evidence

HISTORY_STATS_PATH = "/api/v1/alerts/history/stats"
REPORT_EVIDENCE_LIMIT = 20

GROUP_BY_VALUES: tuple[str, ...] = ("status", "type", "pipeline", "day")
DEFAULT_GROUP_BY = "type"
_STATUS_ORDER = ("new", "ack", "dismiss", "resolve")
_RANGE_CLAMPED = "时间范围超过 31 天，已截取最近 31 天"


@dataclass
class ReportRequest:
    """Validated inputs for one alert report."""

    from_ms: int
    to_ms: int
    pipeline_id: str | None
    group_by: str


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


def normalize_history_stats(
    payload: Any,
    *,
    from_ms: int,
    to_ms: int,
    warnings: list[dict],
) -> dict[str, Any]:
    """Normalize the JSONL history-stats payload without inventing counts."""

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


def _error_text(exc: BaseException) -> str:
    text = redact_text(str(exc).strip())[:300]
    return text or exc.__class__.__name__


def _group_totals(
    group_by: str,
    by_status: dict[str, int],
    by_type: dict[str, int],
    by_pipeline: dict[str, int],
    by_day: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return the selected grouping in a stable, render-friendly order."""

    if group_by == "day":
        return [dict(item) for item in by_day]
    if group_by == "status":
        return [
            {"status": status, "count": by_status.get(status, 0)}
            for status in _STATUS_ORDER
        ]

    mapping = by_type if group_by == "type" else by_pipeline
    rows = [
        {group_by: key, "count": count}
        for key, count in mapping.items()
    ]
    rows.sort(key=lambda row: (-row["count"], row[group_by]))
    return rows


def _valid_epoch(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} 必须是大于 0 的 epoch 毫秒整数")
    return value


async def build_report(
    backend: BackendClient,
    token: str,
    role: Role,
    req: ReportRequest,
    *,
    tz: str = DEFAULT_TZ,
    now_ms: int | None = None,
    warnings: list[dict] | None = None,
) -> dict[str, Any]:
    """Build authoritative report data from history stats plus evidence.

    ``role`` is accepted for the shared tool interface; evidence links are the
    same safe ``{pipeline, dir, name}`` metadata for both roles. The report
    tool applies role-specific card actions.
    """

    # Kept in the interface so future role-specific report metadata does not
    # need a signature change; both roles currently receive identical data.
    _ = role

    from_ms = _valid_epoch(req.from_ms, "from_ms")
    to_ms = _valid_epoch(req.to_ms, "to_ms")
    if to_ms < from_ms:
        raise ValueError("to_ms 必须大于等于 from_ms")

    group_by = req.group_by.strip().lower() if isinstance(req.group_by, str) else ""
    if not group_by:
        group_by = DEFAULT_GROUP_BY
    if group_by not in GROUP_BY_VALUES:
        raise ValueError("group_by 必须是 status|type|pipeline|day")

    pipeline_id = (
        req.pipeline_id.strip() if isinstance(req.pipeline_id, str) else ""
    )
    pipeline_id = pipeline_id or None

    all_warnings: list[dict] = list(warnings or [])
    if to_ms - from_ms > MAX_RANGE_MS:
        from_ms = to_ms - MAX_RANGE_MS
        all_warnings.append(
            {"source": HISTORY_STATS_PATH, "error": _RANGE_CLAMPED}
        )

    as_of_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    as_of = datetime.fromtimestamp(as_of_ms / 1000, zone(tz)).isoformat(
        timespec="seconds"
    )

    params: dict[str, Any] = {"from": from_ms, "to": to_ms}
    if pipeline_id:
        params["pipeline"] = pipeline_id
    payload = await backend.get_json(
        HISTORY_STATS_PATH, token, params=params
    )
    stats = normalize_history_stats(
        payload, from_ms=from_ms, to_ms=to_ms, warnings=all_warnings
    )

    top_evidence: list[dict[str, Any]] = []
    evidence_summary: dict[str, Any] | None = None
    evidence_expired = False
    evidence_expired_reason: str | None = None

    if pipeline_id:
        try:
            evidence = await fetch_evidence(
                backend,
                token,
                pipeline_id,
                from_ms=from_ms,
                to_ms=to_ms,
                limit=REPORT_EVIDENCE_LIMIT,
                now_ms=as_of_ms,
            )
        except BackendError as exc:
            all_warnings.append(
                {"source": EVIDENCE_PATH, "error": _error_text(exc)}
            )
        else:
            top_evidence = [
                dict(item)
                for item in evidence["files"][:REPORT_EVIDENCE_LIMIT]
            ]
            retention_hours = evidence.get("retention_hours") or 0
            range_precedes_retention = (
                retention_hours > 0
                and from_ms
                < as_of_ms - retention_hours * 3600 * 1000
            )
            files_expired = bool(evidence.get("expired"))
            evidence_expired = files_expired or range_precedes_retention
            if range_precedes_retention:
                evidence_expired_reason = "range_exceeds_retention"
            elif files_expired:
                evidence_expired_reason = "files_expired"
            evidence_summary = {
                "retention_hours": retention_hours,
                "expired": files_expired,
                "expired_count": evidence.get("expired_count", 0),
                "missing": bool(evidence.get("missing")),
                "returned": evidence.get("returned", 0),
                "retained_count": evidence.get("retained_count", 0),
                "total": evidence.get("total", 0),
                "has_more": bool(evidence.get("has_more")),
            }
            all_warnings.extend(evidence.get("warnings") or [])

    data: dict[str, Any] = {
        "kind": "report",
        "pipeline_id": pipeline_id,
        "group_by": group_by,
        "from_ms": stats["from_ms"],
        "to_ms": stats["to_ms"],
        "as_of": as_of,
        "as_of_ms": as_of_ms,
        "tz": tz,
        "total": stats["total"],
        "by_status": stats["by_status"],
        "by_type": stats["by_type"],
        "by_pipeline": stats["by_pipeline"],
        "by_day": stats["by_day"],
        "group_totals": _group_totals(
            group_by,
            stats["by_status"],
            stats["by_type"],
            stats["by_pipeline"],
            stats["by_day"],
        ),
        "top_evidence": top_evidence,
        "evidence": evidence_summary,
        "evidence_expired": evidence_expired,
        "truncated": stats["truncated"],
        "warnings": all_warnings,
    }
    if evidence_expired_reason is not None:
        data["evidence_expired_reason"] = evidence_expired_reason
    if pipeline_id is None:
        data["evidence_note"] = "未指定 pipeline_id，报告未附证据链接"
    return data
