"""Pipeline read tools: list, role-scoped detail, and bounded selfcheck.

The backend's sync pipeline list only has ``{id, running, play_url}`` while the
async list adds ``state``/``last_error``. Everything is normalized here so both
shapes produce one card schema and no item is mislabelled as stopped merely
because ``state`` is absent. Selfcheck is expensive, so it is capped at one
call per chat turn and ten seconds.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ..backend import BackendError
from ..cards import card, role_actions
from .base import ALL_ROLES, ToolContext, ToolResult, ToolSpec

LIST_PATH = "/api/v1/pipeline/list"
STATUS_PATH = "/api/v1/pipeline/status"
CONFIG_PATH = "/api/v1/pipeline/get-config"
METRICS_PATH = "/api/v1/metrics"
SELFCHECK_PATH = "/api/v1/selfcheck"

SELFCHECK_TIMEOUT_S = 10.0
SELFCHECK_TURN_FLAG = "selfcheck_pipeline_used"

_LEVELS = ("ok", "warn", "err", "idle")
_PROBLEM_SEVERITY = {"load_failed": 0, "last_error": 1, "fps_zero": 2, "stopped": 3}

_SECRET_KEY_RE = re.compile(
    r"(?i)^(?:.*[_-])?(?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|"
    r"token|password|passwd|secret)$"
)
_URL_USERINFO_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)[^/\s@]+@")
_BEARER_RE = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]+=*")
_SK_RE = re.compile(r"sk-[A-Za-z0-9_-]{6,}")
_URL_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&])(t|sig|signature|apikey|api[_-]?key|access[_-]?token|"
    r"auth[_-]?token|token|password|passwd|secret)=([^&\s]+)"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|apikey|access[_-]?token|auth[_-]?token|token|"
    r"password|passwd|secret)\s*([=:])\s*([^\s&,;]+)"
)


# ---------------------------------------------------------------------------
# Sanitization: no credential ever leaves a tool result or card.
# ---------------------------------------------------------------------------


def _is_secret_key(key: str) -> bool:
    return bool(_SECRET_KEY_RE.match(key.strip()))


def sanitize_text(text: str) -> str:
    """Mask bearer tokens, API keys, query credentials, and URL userinfo."""

    if not isinstance(text, str):
        return ""
    text = _BEARER_RE.sub("Bearer [redacted]", text)
    text = _SK_RE.sub("[redacted]", text)
    text = _URL_USERINFO_RE.sub(r"\1***@", text)
    text = _URL_QUERY_SECRET_RE.sub(
        lambda match: f"{match.group(1)}{match.group(2)}=[redacted]", text
    )
    text = _KV_SECRET_RE.sub(
        lambda match: f"{match.group(1)}{match.group(2)}[redacted]", text
    )
    return text


def sanitize_url(url: Any) -> str:
    """Return a URL with userinfo and secret query values masked."""

    if not isinstance(url, str) or not url.strip():
        return ""
    text = url.strip()
    try:
        parts = urlsplit(text)
    except ValueError:
        return sanitize_text(text)
    if not parts.scheme and not parts.netloc:
        return sanitize_text(text)

    host = parts.hostname
    if host:
        try:
            port = parts.port
        except ValueError:
            port = None
        host_text = f"[{host}]" if ":" in host and not host.startswith("[") else host
        if parts.username is not None or parts.password is not None:
            host_text = "***@" + host_text
        if port is not None:
            host_text += f":{port}"
        netloc = host_text
    else:
        netloc = sanitize_text(parts.netloc)

    pairs = parse_qsl(parts.query, keep_blank_values=True)
    query = urlencode(
        [
            (
                key,
                "***"
                if _is_secret_key(key)
                or key.strip().lower() in {"t", "sig", "signature"}
                else value,
            )
            for key, value in pairs
        ],
        doseq=True,
        safe="*",
    )
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def _scrub_value(value: Any) -> Any:
    """Recursively drop secret keys and sanitize string values."""

    if isinstance(value, dict):
        return {
            key: _scrub_value(item)
            for key, item in value.items()
            if isinstance(key, str) and not _is_secret_key(key)
        }
    if isinstance(value, (list, tuple)):
        return [_scrub_value(item) for item in value]
    if isinstance(value, str):
        return sanitize_text(value)
    return value


# ---------------------------------------------------------------------------
# Backend helpers and normalization
# ---------------------------------------------------------------------------


async def fetch_optional(
    coro: Awaitable[dict], source: str
) -> tuple[dict | None, dict | None]:
    """Await an optional read, returning ``(value, warning)`` on backend error."""

    try:
        return await coro, None
    except BackendError as exc:
        return None, {"source": source, "error": exc.message}


def unpack_optional(
    result: Any, source: str, warnings: list[dict]
) -> dict | None:
    """Unpack a gathered ``fetch_optional`` result into ``warnings``."""

    if isinstance(result, Exception):
        warnings.append({"source": source, "error": type(result).__name__})
        return None
    value, warning = result
    if warning is not None:
        warnings.append(warning)
    return value


def pipeline_metric_maps(
    metrics: Any,
) -> tuple[dict[str, float], dict[str, str]]:
    """Extract per-pipeline FPS (max node) and encoder placement from metrics."""

    fps_map: dict[str, float] = {}
    encoder_map: dict[str, str] = {}
    if not isinstance(metrics, dict):
        return fps_map, encoder_map

    pipelines = metrics.get("pipelines")
    if isinstance(pipelines, dict):
        for pipeline_id, nodes in pipelines.items():
            if not isinstance(pipeline_id, str) or not isinstance(nodes, list):
                continue
            node_fps: list[float] = []
            sink_fps: list[float] = []
            sink_seen = False
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                node_type = node.get("type")
                if not isinstance(node_type, str):
                    node_type = node.get("node_type")
                is_sink = (
                    isinstance(node_type, str)
                    and node_type.strip().lower() == "rtmp_sink"
                )
                if is_sink:
                    sink_seen = True
                value = node.get("fps")
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    node_fps.append(float(value))
                    if is_sink:
                        sink_fps.append(float(value))
            # The wall UI cares about the encoder/sink rate: a live source with
            # a dead RTMP sink is a problem, so prefer the sink node's FPS.
            if sink_seen:
                if sink_fps:
                    fps_map[pipeline_id] = round(max(sink_fps), 2)
            elif node_fps:
                fps_map[pipeline_id] = round(max(node_fps), 2)

    encoder = metrics.get("encoder")
    if isinstance(encoder, dict):
        for key, kind in (
            ("hw_pipelines", "hw"),
            ("fallback_pipelines", "fallback"),
        ):
            ids = encoder.get(key)
            if not isinstance(ids, list):
                continue
            for pipeline_id in ids:
                if isinstance(pipeline_id, str) and pipeline_id:
                    encoder_map.setdefault(pipeline_id, kind)
    return fps_map, encoder_map


def normalize_pipeline_item(
    item: Any,
    *,
    fps: float | None = None,
    encoder: str | None = None,
) -> dict | None:
    """Normalize a sync or async list/status item; ``None`` when unusable."""

    if not isinstance(item, dict):
        return None
    raw_id = item.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        return None
    pipeline_id = raw_id.strip()

    raw_state = item.get("state")
    if isinstance(raw_state, str) and raw_state.strip():
        state = raw_state.strip().lower()
    else:
        state = ""

    raw_running = item.get("running")
    running = raw_running if isinstance(raw_running, bool) else None
    if not state:
        if running is True:
            state = "running"
        elif running is False:
            state = "stopped"
        else:
            state = "unknown"
    if running is None:
        if state == "running":
            running = True
        elif state in {"stopped", "load_failed"}:
            running = False

    raw_play_url = item.get("play_url")
    play_url = sanitize_url(raw_play_url)
    raw_last_error = item.get("last_error")
    last_error = (
        sanitize_text(raw_last_error) if isinstance(raw_last_error, str) else ""
    )

    fps_value: float | None = None
    if isinstance(fps, (int, float)) and not isinstance(fps, bool):
        fps_value = round(float(fps), 2)
    encoder_value = encoder if encoder in {"hw", "fallback"} else None

    reasons: list[str] = []
    if state in {"stopped", "load_failed"}:
        reasons.append(state)
    if last_error:
        reasons.append("last_error")
    if fps_value is not None and fps_value <= 0:
        reasons.append("fps_zero")

    return {
        "id": pipeline_id,
        "state": state,
        "running": running,
        "play_url": play_url,
        "last_error": last_error,
        "fps": fps_value,
        "encoder": encoder_value,
        "problem_reasons": reasons,
    }


def count_pipelines(items: list[dict]) -> dict[str, int]:
    """Count running/stopped/load_failed/other without inventing a state."""

    counts = {
        "total": len(items),
        "running": 0,
        "stopped": 0,
        "load_failed": 0,
        "other": 0,
    }
    for item in items:
        if item["running"] is True:
            counts["running"] += 1
        elif item["state"] == "load_failed":
            counts["load_failed"] += 1
        elif item["state"] == "stopped":
            counts["stopped"] += 1
        else:
            counts["other"] += 1
    return counts


def _problem_key(item: dict) -> tuple[int, str]:
    severity = min(
        (_PROBLEM_SEVERITY.get(reason, 9) for reason in item["problem_reasons"]),
        default=9,
    )
    return severity, item["id"]


def _problem_summary(item: dict) -> dict:
    return {
        "id": item["id"],
        "state": item["state"],
        "running": item["running"],
        "fps": item["fps"],
        "last_error": item["last_error"],
        "reasons": list(item["problem_reasons"]),
    }


def pipeline_overview(
    payload: Any,
    metrics: dict | None,
    warnings: list[dict],
) -> dict:
    """Build the shared list/situation overview with normalized pipelines."""

    fps_map, encoder_map = pipeline_metric_maps(metrics)
    if not isinstance(payload, dict) or not isinstance(
        payload.get("pipelines"), list
    ):
        warnings.append(
            {"source": LIST_PATH, "error": "invalid pipelines payload"}
        )
        raw_items: list[Any] = []
    else:
        raw_items = payload["pipelines"]

    items: list[dict] = []
    for raw_item in raw_items:
        raw_id = raw_item.get("id") if isinstance(raw_item, dict) else None
        pipeline_id = raw_id.strip() if isinstance(raw_id, str) else ""
        item = normalize_pipeline_item(
            raw_item,
            fps=fps_map.get(pipeline_id),
            encoder=encoder_map.get(pipeline_id),
        )
        if item is not None:
            items.append(item)
    items.sort(key=lambda entry: entry["id"])

    problems = sorted(
        (item for item in items if item["problem_reasons"]),
        key=_problem_key,
    )
    return {
        **count_pipelines(items),
        "problem_pipelines": [item["id"] for item in problems],
        "problems": [_problem_summary(item) for item in problems],
        "pipelines": items,
        "warnings": warnings,
    }


def _require_pipeline_id(args: Any) -> str | None:
    if not isinstance(args, dict):
        return None
    value = args.get("pipeline_id")
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------


async def _list_pipelines(args: dict, ctx: ToolContext) -> ToolResult:
    warnings: list[dict] = []
    list_result, metrics_result = await asyncio.gather(
        ctx.backend.get_json(LIST_PATH, ctx.token),
        fetch_optional(ctx.backend.get_json(METRICS_PATH, ctx.token), METRICS_PATH),
        return_exceptions=True,
    )
    if isinstance(list_result, BaseException):
        raise list_result
    metrics = unpack_optional(metrics_result, METRICS_PATH, warnings)
    data = pipeline_overview(list_result, metrics, warnings)
    return ToolResult(
        data=data,
        card=card("pipelines", "管线列表", data, role_actions(ctx.role)),
    )


def _find_string(value: Any, keys: tuple[str, ...], depth: int = 0) -> str:
    if depth > 8:
        return ""
    if isinstance(value, dict):
        for key in keys:
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                return item.strip()
        for item in value.values():
            found = _find_string(item, keys, depth + 1)
            if found:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_string(item, keys, depth + 1)
            if found:
                return found
    return ""


def _find_pipeline_item(payload: Any, pipeline_id: str) -> dict | None:
    """Return the matching item from a `/pipeline/list` payload, if any."""

    if not isinstance(payload, dict):
        return None
    items = payload.get("pipelines")
    if not isinstance(items, list):
        return None
    for item in items:
        if isinstance(item, dict) and item.get("id") == pipeline_id:
            return item
    return None


def _add_evidence_dir(values: list[str], candidate: Any) -> None:
    if isinstance(candidate, str) and candidate.strip():
        directory = candidate.strip()
        if directory not in values:
            values.append(directory)


def _find_model_paths(value: Any, depth: int = 0) -> list[str]:
    if depth > 8:
        return []
    paths: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "model_path" and isinstance(item, str) and item.strip():
                paths.append(item.strip())
            else:
                paths.extend(_find_model_paths(item, depth + 1))
    elif isinstance(value, list):
        for item in value:
            paths.extend(_find_model_paths(item, depth + 1))
    return paths


async def _get_pipeline_detail(args: dict, ctx: ToolContext) -> ToolResult:
    pipeline_id = _require_pipeline_id(args)
    if pipeline_id is None:
        return ToolResult(data={"error": "需要提供有效的 pipeline_id"})

    warnings: list[dict] = []
    results = await asyncio.gather(
        ctx.backend.post_json(STATUS_PATH, ctx.token, {"id": pipeline_id}),
        ctx.backend.get_json(CONFIG_PATH, ctx.token, params={"id": pipeline_id}),
        ctx.backend.get_json(LIST_PATH, ctx.token),
        return_exceptions=True,
    )
    status_result, config_result, list_result = results
    if isinstance(status_result, BaseException):
        raise status_result
    if isinstance(config_result, BackendError):
        if config_result.status == 404:
            # A saved pipeline may exist without a config file (e.g. runtime
            # created); still return its live status with a warning.
            warnings.append(
                {"source": CONFIG_PATH, "error": config_result.message}
            )
            config_result = None
        else:
            raise config_result
    elif isinstance(config_result, BaseException):
        raise config_result
    if isinstance(list_result, BackendError):
        warnings.append({"source": LIST_PATH, "error": list_result.message})
        list_result = None
    elif isinstance(list_result, BaseException):
        raise list_result

    list_item = _find_pipeline_item(list_result, pipeline_id)
    if list_result is not None and list_item is None:
        warnings.append(
            {"source": LIST_PATH, "error": "pipeline not found in list"}
        )

    status_item = dict(status_result)
    status_item.setdefault("id", pipeline_id)
    if list_item is not None:
        list_play_url = list_item.get("play_url")
        if isinstance(list_play_url, str) and list_play_url.strip():
            status_item["play_url"] = list_play_url
    normalized = normalize_pipeline_item(status_item) or {
        "id": pipeline_id,
        "state": "unknown",
        "running": None,
        "play_url": "",
        "last_error": "",
        "fps": None,
        "encoder": None,
        "problem_reasons": [],
    }

    if config_result is None:
        nodes = []
        edges = []
    else:
        graph = config_result.get("graph")
        if isinstance(graph, dict):
            raw_nodes = graph.get("nodes")
            nodes = raw_nodes if isinstance(raw_nodes, list) else []
            raw_edges = graph.get("edges")
            edges = raw_edges if isinstance(raw_edges, list) else []
            if not isinstance(raw_nodes, list):
                warnings.append(
                    {"source": CONFIG_PATH, "error": "missing graph.nodes"}
                )
        else:
            nodes = []
            edges = []
            warnings.append({"source": CONFIG_PATH, "error": "missing graph"})

    sources: list[dict] = []
    push_urls: list[str] = []
    evidence_dirs: list[str] = []
    rules: list[dict] = []
    models: list[dict] = []

    # The runtime list already extracted evidence directories; prefer it and
    # fall back to the saved config (both legacy and standard node shapes).
    if list_item is not None:
        raw_dirs = list_item.get("evidence_dirs")
        if isinstance(raw_dirs, list):
            for candidate in raw_dirs:
                _add_evidence_dir(evidence_dirs, candidate)

    for raw_node in nodes:
        if not isinstance(raw_node, dict):
            continue
        node_id = raw_node.get("id")
        node_id = node_id.strip() if isinstance(node_id, str) else ""
        raw_type = raw_node.get("type")
        node_type = raw_type.strip() if isinstance(raw_type, str) else ""
        params = raw_node.get("params")
        if not isinstance(params, dict):
            params = {}

        if node_type.endswith("source"):
            url = _find_string(params, ("url", "input_url", "source_url"))
            if url:
                sources.append(
                    {
                        "node": node_id,
                        "type": node_type,
                        "url": sanitize_url(url),
                    }
                )
        if node_type.endswith("sink"):
            output_url = _find_string(params, ("output_url", "url"))
            if output_url:
                push_urls.append(output_url)
        if node_type in {"evidence", "evidence_recorder"}:
            video = params.get("video")
            if isinstance(video, dict):
                _add_evidence_dir(evidence_dirs, video.get("output_dir"))
            _add_evidence_dir(evidence_dirs, params.get("output_dir"))
            snapshot = params.get("snapshot")
            if isinstance(snapshot, dict):
                _add_evidence_dir(evidence_dirs, snapshot.get("output_dir"))
        if node_type == "alert":
            raw_rules = params.get("rules")
            if isinstance(raw_rules, list):
                for raw_rule in raw_rules:
                    if not isinstance(raw_rule, dict):
                        continue
                    raw_rule_type = raw_rule.get("type")
                    rule_type = (
                        raw_rule_type.strip()
                        if isinstance(raw_rule_type, str)
                        else ""
                    )
                    rule_params = raw_rule.get("params")
                    if not isinstance(rule_params, dict):
                        rule_params = {}
                    raw_name = rule_params.get("name")
                    name = (
                        raw_name.strip()
                        if isinstance(raw_name, str) and raw_name.strip()
                        else rule_type
                    )
                    rules.append(
                        {
                            "node": node_id,
                            "type": rule_type,
                            "name": sanitize_text(name),
                            "params": _scrub_value(rule_params),
                        }
                    )
        for model_path in _find_model_paths(params):
            models.append(
                {
                    "node": node_id,
                    "type": node_type,
                    "model_path": sanitize_text(model_path),
                }
            )

    data: dict[str, Any] = {
        "id": pipeline_id,
        "state": normalized["state"],
        "running": normalized["running"],
        "play_url": normalized["play_url"],
        "last_error": normalized["last_error"],
        "problem_reasons": normalized["problem_reasons"],
        "sources": sources,
        "push": {
            "enabled": bool(push_urls),
            "output_url": sanitize_url(push_urls[0]) if push_urls else "",
        },
        "evidence_dirs": evidence_dirs,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "rule_count": len(rules),
        "model_count": len(models),
        "warnings": warnings,
    }
    if ctx.role == "dev":
        # Rule/model detail is dev-only; raw graph is never returned because it
        # can contain credentials and is not needed by either role.
        data["rules"] = rules
        data["models"] = models

    return ToolResult(
        data=data,
        card=card(
            "pipeline_detail",
            f"管线详情：{pipeline_id}",
            data,
            role_actions(ctx.role, pipeline_id),
        ),
    )


def normalize_selfcheck_checks(raw_checks: Any, role: str) -> list[dict]:
    """Normalize selfcheck checks and hide model paths from impl."""

    if not isinstance(raw_checks, list):
        return []
    checks: list[dict] = []
    for raw_check in raw_checks:
        if not isinstance(raw_check, dict):
            continue
        raw_key = raw_check.get("key")
        key = raw_key.strip() if isinstance(raw_key, str) else ""
        raw_label = raw_check.get("label")
        label = raw_label.strip() if isinstance(raw_label, str) else key
        raw_level = raw_check.get("level")
        level = raw_level.strip().lower() if isinstance(raw_level, str) else ""
        if level not in _LEVELS:
            level = "idle"
        raw_detail = raw_check.get("detail")
        detail = raw_detail.strip() if isinstance(raw_detail, str) else ""
        if role != "dev" and key == "model":
            detail = "模型文件检查已完成（实施角色不展示路径）"
        checks.append(
            {
                "key": key,
                "label": label,
                "level": level,
                "detail": sanitize_text(detail),
            }
        )
    return checks


async def _selfcheck_pipeline(args: dict, ctx: ToolContext) -> ToolResult:
    pipeline_id = _require_pipeline_id(args)
    if pipeline_id is None:
        return ToolResult(data={"error": "需要提供有效的 pipeline_id"})

    if ctx.turn_flags.get(SELFCHECK_TURN_FLAG):
        return ToolResult(
            data={
                "error": "本轮对话已执行过一次自检，每轮最多一路；请根据已有结果排查，或下一轮再试。",
                "reason": "once_per_turn",
            }
        )
    # Set before the request so a timeout cannot be retried in the same turn.
    ctx.turn_flags[SELFCHECK_TURN_FLAG] = True

    payload = await ctx.backend.get_json(
        SELFCHECK_PATH,
        ctx.token,
        params={"id": pipeline_id},
        timeout_s=SELFCHECK_TIMEOUT_S,
    )
    raw_checks = payload.get("checks") if isinstance(payload, dict) else None
    checks = normalize_selfcheck_checks(raw_checks, ctx.role)
    counts = {level: 0 for level in _LEVELS}
    for check in checks:
        counts[check["level"]] += 1

    data: dict[str, Any] = {
        "id": pipeline_id,
        "checks": checks,
        "counts": counts,
    }
    if not isinstance(raw_checks, list):
        data["warnings"] = [
            {"source": SELFCHECK_PATH, "error": "missing checks payload"}
        ]
    return ToolResult(
        data=data,
        card=card(
            "selfcheck",
            f"自检结果：{pipeline_id}",
            data,
            role_actions(ctx.role, pipeline_id),
        ),
    )


_PIPELINE_ID_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "pipeline_id": {
            "type": "string",
            "description": "管线 ID",
            "minLength": 1,
        }
    },
    "required": ["pipeline_id"],
    "additionalProperties": False,
}

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="list_pipelines",
        description=(
            "列出所有管线的状态、FPS、编码器、播放地址、最近错误和问题管线。"
        ),
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        roles=ALL_ROLES,
        read_only=True,
        handler=_list_pipelines,
    ),
    ToolSpec(
        name="get_pipeline_detail",
        description=(
            "查看指定管线的配置摘要：源、推流、规则、模型和证据目录；"
            "按角色裁剪模型路径和原始图，始终隐藏密钥。"
        ),
        parameters=_PIPELINE_ID_PARAMETERS,
        roles=ALL_ROLES,
        read_only=True,
        handler=_get_pipeline_detail,
    ),
    ToolSpec(
        name="selfcheck_pipeline",
        description=(
            "对指定管线做一次环境自检（运行状态、源、模型、推流、播放、证据）；"
            "每轮对话最多一次，超时 10 秒。"
        ),
        parameters=_PIPELINE_ID_PARAMETERS,
        roles=ALL_ROLES,
        read_only=True,
        handler=_selfcheck_pipeline,
    ),
]
