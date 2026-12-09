"""Backend log tail tool with strict role and redaction rules.

The C++ service allows ``dev`` to query logs globally, while ``impl`` must pass
a non-empty pipeline. The agent enforces the same rule before making a request,
redacts credentials from every returned field, and exposes at most 200 lines.
"""

from __future__ import annotations

from typing import Any

from ..cards import card, role_actions
from ..redact import redact_text
from .base import ALL_ROLES, ToolContext, ToolResult, ToolSpec

LOGS_PATH = "/api/v1/logs"

DEFAULT_LOG_LIMIT = 50
MAX_LOG_LIMIT = 200
_LEVEL_ALIASES = {"warning": "warn", "err": "error", "critical": "error"}


def _optional_pipeline_id(args: Any) -> str | None:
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


def _text(value: Any, *, max_length: int | None = None) -> str:
    if not isinstance(value, str):
        return ""
    text = redact_text(value.strip())
    if max_length is not None:
        text = text[:max_length]
    return text


def _normalize_levels(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    parts: list[str] = []
    for part in raw.split(","):
        value = part.strip().lower()
        if not value:
            continue
        value = _LEVEL_ALIASES.get(value, value)
        if value not in parts:
            parts.append(value)
    return ",".join(parts)


def _normalize_line(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    return {
        "ts": _text(raw.get("ts")),
        "level": _text(raw.get("level")),
        "src": _text(raw.get("src")),
        "pipeline": _text(raw.get("pipeline")),
        "node": _text(raw.get("node")),
        "msg": _text(raw.get("msg"), max_length=2000),
    }


def _matches_query(line: dict, query: str) -> bool:
    haystack = " ".join(
        str(line.get(key, ""))
        for key in ("ts", "level", "src", "pipeline", "node", "msg")
    ).lower()
    return query in haystack


async def _get_logs(args: dict, ctx: ToolContext) -> ToolResult:
    if not isinstance(args, dict):
        args = {}
    pipeline_id = _optional_pipeline_id(args)
    if ctx.role == "impl" and pipeline_id is None:
        return ToolResult(
            data={
                "error": "实施角色查询日志必须指定 pipeline_id（不能查询全局日志）"
            }
        )

    limit = _bounded_limit(args, DEFAULT_LOG_LIMIT, MAX_LOG_LIMIT)
    levels = _normalize_levels(args.get("level"))
    since = args.get("since")
    since = since.strip() if isinstance(since, str) else ""
    query = args.get("q")
    query = query.strip().lower() if isinstance(query, str) else ""

    params: dict[str, Any] = {"limit": limit}
    if pipeline_id:
        params["pipeline"] = pipeline_id
    if levels:
        params["levels"] = levels
    if since:
        params["since"] = since

    payload = await ctx.backend.get_json(LOGS_PATH, ctx.token, params=params)
    warnings: list[dict] = []
    raw_lines = payload.get("lines") if isinstance(payload, dict) else None
    if not isinstance(raw_lines, list):
        warnings.append({"source": LOGS_PATH, "error": "missing lines"})
        raw_lines = []

    lines: list[dict] = []
    for raw_line in raw_lines:
        line = _normalize_line(raw_line)
        if line is None:
            continue
        if query and not _matches_query(line, query):
            continue
        lines.append(line)
    lines = lines[:limit]

    raw_matched = payload.get("matched") if isinstance(payload, dict) else None
    matched = (
        raw_matched
        if isinstance(raw_matched, int) and not isinstance(raw_matched, bool)
        else len(raw_lines)
    )
    raw_file = payload.get("file") if isinstance(payload, dict) else None
    raw_levels = payload.get("levels") if isinstance(payload, dict) else None
    data: dict[str, Any] = {
        "pipeline": pipeline_id or "",
        "file": _text(raw_file),
        "levels": levels or _text(raw_levels),
        "since": since,
        "limit": limit,
        "matched": matched,
        "returned": len(lines),
        "truncated": matched > len(lines),
        "lines": lines,
        "warnings": warnings,
    }
    return ToolResult(
        data=data,
        card=card(
            "logs",
            f"日志：{pipeline_id}" if pipeline_id else "日志（全局）",
            data,
            role_actions(ctx.role, pipeline_id),
        ),
    )


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="get_logs",
        description=(
            "查看后端日志（脱敏，最多 200 行）；实施角色必须指定 pipeline_id，"
            "研发角色可全局查询；可按级别、关键词和起始时间过滤。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "pipeline_id": {
                    "type": "string",
                    "description": "管线 ID（实施角色必填）",
                    "minLength": 1,
                },
                "level": {
                    "type": "string",
                    "description": "日志级别：info/warn/error，可逗号分隔",
                },
                "q": {
                    "type": "string",
                    "description": "在返回日志行中做不区分大小写的关键词过滤",
                },
                "since": {
                    "type": "string",
                    "description": "只返回该 spdlog 时间戳之后的日志",
                },
                "limit": {
                    "type": "integer",
                    "description": "返回行数（默认 50，最多 200）",
                    "minimum": 1,
                    "maximum": MAX_LOG_LIMIT,
                    "default": DEFAULT_LOG_LIMIT,
                },
            },
            "additionalProperties": False,
        },
        roles=ALL_ROLES,
        read_only=True,
        handler=_get_logs,
    ),
]
