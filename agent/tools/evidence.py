"""Evidence listing tool.

Only the retention-aware metadata from ``/api/v1/evidence/list`` is exposed:
frontend links are built from ``{pipeline, dir, name}`` and file bytes/content
are never fetched or embedded. Files older than the server-reported retention
window are marked expired and excluded from the card's retained-file links.
"""

from __future__ import annotations

import time
from typing import Any

from ..cards import card, role_actions
from ..redact import redact_text
from .base import ALL_ROLES, ToolContext, ToolResult, ToolSpec

EVIDENCE_PATH = "/api/v1/evidence/list"

DEFAULT_EVIDENCE_LIMIT = 50
MAX_EVIDENCE_LIMIT = 200
MAX_RANGE_MS = 31 * 86400 * 1000
_EVIDENCE_KINDS = {"all", "image", "video", "other"}


class _ArgError(ValueError):
    """An invalid tool argument that should become an error tool result."""


def _require_pipeline_id(args: Any) -> str | None:
    if not isinstance(args, dict):
        return None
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


def _epoch_ms(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise _ArgError(f"{name} 必须是 epoch 毫秒整数")
    if value <= 0:
        raise _ArgError(f"{name} 必须大于 0")
    return value


def _range_ms(args: dict) -> tuple[int | None, int | None, list[dict]]:
    from_ms = _epoch_ms(args.get("from"), "from")
    to_ms = _epoch_ms(args.get("to"), "to")
    warnings: list[dict] = []
    if from_ms is not None and to_ms is not None:
        if to_ms < from_ms:
            raise _ArgError("to 必须大于等于 from")
        if to_ms - from_ms > MAX_RANGE_MS:
            from_ms = to_ms - MAX_RANGE_MS
            warnings.append(
                {
                    "source": EVIDENCE_PATH,
                    "error": "时间范围超过 31 天，已截取最近 31 天",
                }
            )
    return from_ms, to_ms, warnings


def _int(value: Any, default: int = 0) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return default


def _text(value: Any, *, max_length: int | None = None) -> str:
    if not isinstance(value, str):
        return ""
    text = redact_text(value.strip())
    if max_length is not None:
        text = text[:max_length]
    return text


def _normalize_file(raw: Any, pipeline_id: str) -> dict | None:
    if not isinstance(raw, dict):
        return None
    name = _text(raw.get("name"), max_length=500)
    dir_index = raw.get("dir_index")
    if not name or isinstance(dir_index, bool) or not isinstance(dir_index, int):
        return None
    return {
        "pipeline": pipeline_id,
        "dir": dir_index,
        "name": name,
        "kind": _text(raw.get("kind")),
        "category": _text(raw.get("category")),
        "size": _int(raw.get("size")),
        "mtime_ms": _int(raw.get("mtime_ms")),
    }


def _link(item: dict) -> dict:
    """Return only the metadata needed to build an evidence file URL."""

    return {
        "pipeline": item["pipeline"],
        "dir": item["dir"],
        "name": item["name"],
    }


async def _list_evidence(args: dict, ctx: ToolContext) -> ToolResult:
    if not isinstance(args, dict):
        args = {}
    pipeline_id = _require_pipeline_id(args)
    if pipeline_id is None:
        return ToolResult(data={"error": "需要提供有效的 pipeline_id"})

    try:
        from_ms, to_ms, warnings = _range_ms(args)
    except _ArgError as exc:
        return ToolResult(data={"error": str(exc)})

    kind = args.get("kind")
    if isinstance(kind, str) and kind.strip():
        kind = kind.strip().lower()
        if kind not in _EVIDENCE_KINDS:
            return ToolResult(
                data={"error": "kind 必须是 all|image|video|other"}
            )
        if kind == "all":
            kind = None
    else:
        kind = None

    limit = _bounded_limit(
        args, DEFAULT_EVIDENCE_LIMIT, MAX_EVIDENCE_LIMIT
    )
    params: dict[str, Any] = {"pipeline": pipeline_id, "limit": limit}
    if kind:
        params["kind"] = kind
    if from_ms is not None:
        params["from"] = from_ms
    if to_ms is not None:
        params["to"] = to_ms

    payload = await ctx.backend.get_json(EVIDENCE_PATH, ctx.token, params=params)
    raw_files = payload.get("files") if isinstance(payload, dict) else None
    if not isinstance(raw_files, list):
        warnings.append({"source": EVIDENCE_PATH, "error": "missing files"})
        raw_files = []

    retention = payload.get("retention_hours") if isinstance(payload, dict) else 0
    retention_hours = _int(retention)
    if retention_hours < 0:
        retention_hours = 0
    cutoff_ms = (
        int(time.time() * 1000) - retention_hours * 3600 * 1000
        if retention_hours > 0
        else None
    )

    normalized: list[dict] = []
    for raw_file in raw_files:
        item = _normalize_file(raw_file, pipeline_id)
        if item is None:
            continue
        if kind is not None and item["kind"] != kind:
            continue
        normalized.append(item)

    retained: list[dict] = []
    expired_count = 0
    for item in normalized:
        mtime_ms = item["mtime_ms"]
        if (
            cutoff_ms is not None
            and mtime_ms > 0
            and mtime_ms < cutoff_ms
        ):
            expired_count += 1
        else:
            retained.append(_link(item))

    raw_total = payload.get("total") if isinstance(payload, dict) else None
    total = (
        raw_total
        if isinstance(raw_total, int) and not isinstance(raw_total, bool)
        else len(normalized)
    )
    raw_has_more = payload.get("has_more") if isinstance(payload, dict) else None
    has_more = (
        raw_has_more
        if isinstance(raw_has_more, bool)
        else total > len(normalized)
    )
    missing = not normalized

    if expired_count:
        notice = (
            f"{expired_count} 个证据文件已过期"
            f"（超过 retention_hours={retention_hours}），不再提供链接"
        )
    elif missing:
        notice = "没有找到证据文件，可能尚未产生或已过期"
    else:
        notice = ""

    data: dict[str, Any] = {
        "pipeline": pipeline_id,
        "files": retained,
        "returned": len(normalized),
        "retained_count": len(retained),
        "expired_count": expired_count,
        "expired": expired_count > 0,
        "total": total,
        "has_more": has_more,
        "retention_hours": retention_hours,
        "missing": missing,
        "notice": notice,
        "warnings": warnings,
    }
    return ToolResult(
        data=data,
        card=card(
            "evidence",
            f"证据：{pipeline_id}",
            data,
            role_actions(ctx.role, pipeline_id),
        ),
    )


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="list_evidence",
        description=(
            "列出指定管线保留期内的证据文件（快照/录像），返回可点击的"
            "管线、目录序号和文件名元数据；不读取文件内容，过期证据标为已过期。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "pipeline_id": {
                    "type": "string",
                    "description": "管线 ID",
                    "minLength": 1,
                },
                "from": {
                    "type": "integer",
                    "description": "起始时间（epoch 毫秒）",
                },
                "to": {
                    "type": "integer",
                    "description": "结束时间（epoch 毫秒）",
                },
                "kind": {
                    "type": "string",
                    "description": "证据类型",
                    "enum": sorted(_EVIDENCE_KINDS),
                },
                "limit": {
                    "type": "integer",
                    "description": "返回条数（默认 50，最多 200）",
                    "minimum": 1,
                    "maximum": MAX_EVIDENCE_LIMIT,
                    "default": DEFAULT_EVIDENCE_LIMIT,
                },
            },
            "required": ["pipeline_id"],
            "additionalProperties": False,
        },
        roles=ALL_ROLES,
        read_only=True,
        handler=_list_evidence,
    ),
]
