"""Algorithm/model catalog and template listing tools.

``list_alert_catalog`` returns the backend's alert categories and rules,
grouped for UI cards. ``list_algorithms`` merges that catalog with the four
inference model directories and the HAL backend list, then marks every model
category and alert rule as available or missing. ``list_templates`` lists the
published templates; dev additionally gets a compact document summary derived
from ``/templates/get``, while impl only ever sees names/versions/descriptions.
No raw graph, credential, or (for impl) absolute model path is forwarded.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from ..auth import Role
from ..backend import BackendError
from ..cards import card
from ..redact import redact_text
from .base import ALL_ROLES, ToolContext, ToolResult, ToolSpec

ALERT_CATALOG_PATH = "/api/v1/alert-catalog"
MODELS_PATH = "/api/v1/models"
BACKENDS_PATH = "/api/v1/backends"
TEMPLATES_PATH = "/api/v1/templates"
TEMPLATE_GET_PATH = "/api/v1/templates/get"

MODEL_CATEGORIES: tuple[str, ...] = ("detect", "pose", "action", "relation")
_BACKEND_KEYS: tuple[str, ...] = (
    "inference",
    "detection",
    "pose_estimation",
    "action_recognition",
    "image_accelerator",
    "video_codec",
)
_MODEL_EXTENSIONS: tuple[str, ...] = (
    ".engine",
    ".onnx",
    ".pth",
    ".pt",
    ".npz",
)
# Alert rules name model roles; the model listing endpoint is organized by
# inference category. This mapping lets the tool compare the two layers without
# ever claiming a missing role is available.
_MODEL_ROLE_CATEGORIES: dict[str, str] = {
    "detect": "detect",
    "pose": "pose",
    "action": "action",
    "relation": "relation",
    "person_behavior_det": "detect",
    "scene_det": "detect",
    "boundary_det": "detect",
    "yoloe_det": "detect",
}
# Filename hints for roles that share a category with other roles (all of
# detect): the category alone cannot distinguish person/scene/boundary/yoloe.
# Roles that own their category (pose/action/relation) are checked at category
# level; person_behavior_det has no reliable filename hint, so it is explicitly
# labelled category-level instead of pretending role-level certainty.
_MODEL_ROLE_FILE_HINTS: dict[str, tuple[str, ...]] = {
    "scene_det": ("scene",),
    "boundary_det": ("boundary", "child_wall_gate"),
    "yoloe_det": ("yoloe",),
}

_MAX_TEXT = 500
_MAX_LIST_ITEMS = 50


def _text(value: Any, *, max_length: int = _MAX_TEXT) -> str:
    if not isinstance(value, str):
        return ""
    return redact_text(value.strip())[:max_length]


def _int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return 0


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        raw_items = [value]
    elif isinstance(value, list):
        raw_items = value
    else:
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in raw_items[:_MAX_LIST_ITEMS]:
        text = _text(item, max_length=120)
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def _error_text(exc: BaseException) -> str:
    text = redact_text(str(exc).strip())[:300]
    return text or exc.__class__.__name__


def _catalog_data(payload: Any, warnings: list[dict]) -> dict[str, Any]:
    """Normalize ``/alert-catalog`` into ordered categories with rules."""

    if not isinstance(payload, dict):
        warnings.append(
            {"source": ALERT_CATALOG_PATH, "error": "invalid catalog payload"}
        )
        payload = {}

    categories: list[dict[str, Any]] = []
    known_categories: set[str] = set()

    raw_categories = payload.get("categories")
    if isinstance(raw_categories, list):
        for raw in raw_categories:
            if not isinstance(raw, dict):
                continue
            category_id = _text(raw.get("id"), max_length=120)
            if not category_id or category_id in known_categories:
                continue
            label = _text(raw.get("label"), max_length=120) or category_id
            raw_order = raw.get("order")
            order = (
                raw_order
                if isinstance(raw_order, int) and not isinstance(raw_order, bool)
                else 1_000_000 + len(categories)
            )
            categories.append(
                {"id": category_id, "label": label, "order": order}
            )
            known_categories.add(category_id)
    else:
        warnings.append(
            {"source": ALERT_CATALOG_PATH, "error": "missing categories"}
        )

    raw_rules = payload.get("rules")
    rule_items: list[tuple[str, dict]] = []
    if isinstance(raw_rules, dict):
        for rule_type, meta in raw_rules.items():
            if isinstance(rule_type, str) and isinstance(meta, dict):
                rule_items.append((rule_type, meta))
    elif isinstance(raw_rules, list):
        # Tolerate a future list-shaped catalog while keeping the documented
        # object shape authoritative.
        for meta in raw_rules:
            if isinstance(meta, dict) and isinstance(meta.get("type"), str):
                rule_items.append((meta["type"], meta))
    else:
        warnings.append({"source": ALERT_CATALOG_PATH, "error": "missing rules"})

    rules_by_category: dict[str, list[dict]] = {}
    rule_count = 0
    for raw_type, meta in rule_items:
        rule_type = _text(raw_type, max_length=120)
        if not rule_type:
            continue
        category_id = _text(meta.get("category"), max_length=120) or "未分类"
        rule = {
            "type": rule_type,
            "label": _text(meta.get("label"), max_length=120) or rule_type,
            "severity": _text(meta.get("severity"), max_length=20),
            "required_models": _string_list(meta.get("required_models")),
            "required_classes": _string_list(meta.get("required_classes")),
            "required_labels": _string_list(meta.get("required_labels")),
        }
        rules_by_category.setdefault(category_id, []).append(rule)
        rule_count += 1

    # Never silently drop a rule whose category is absent from the catalog.
    next_order = max(
        (category["order"] for category in categories), default=0
    ) + 1
    for category_id in rules_by_category:
        if category_id in known_categories:
            continue
        categories.append(
            {"id": category_id, "label": category_id, "order": next_order}
        )
        known_categories.add(category_id)
        next_order += 1

    for category in categories:
        rules = rules_by_category.get(category["id"], [])
        category["rules"] = rules
        category["rule_count"] = len(rules)
    categories.sort(key=lambda category: category["order"])

    return {
        "categories": categories,
        "category_count": len(categories),
        "rule_count": rule_count,
    }


def _model_files(
    payload: Any, category: str, warnings: list[dict]
) -> list[dict[str, Any]]:
    source = f"{MODELS_PATH}?category={category}"
    if not isinstance(payload, dict):
        warnings.append({"source": source, "error": "invalid model payload"})
        return []
    raw_files = payload.get("files")
    if not isinstance(raw_files, list):
        warnings.append({"source": source, "error": "missing files"})
        return []

    files: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_files:
        if not isinstance(raw, dict):
            continue
        name = _text(raw.get("name"), max_length=255)
        if not name or name in seen:
            continue
        seen.add(name)
        files.append(
            {
                "name": name,
                "path": _text(raw.get("path"), max_length=1000),
                "size": _int(raw.get("size")),
                "mtime_ms": _int(raw.get("mtime_ms")),
            }
        )
    return files


def _backends(payload: Any, warnings: list[dict]) -> dict[str, list[dict]]:
    if not isinstance(payload, dict):
        warnings.append(
            {"source": BACKENDS_PATH, "error": "invalid backends payload"}
        )
        return {key: [] for key in _BACKEND_KEYS}

    result: dict[str, list[dict]] = {}
    for key in _BACKEND_KEYS:
        entries = payload.get(key)
        normalized: list[dict] = []
        if isinstance(entries, list):
            for raw in entries:
                if not isinstance(raw, dict):
                    continue
                backend = _text(raw.get("backend"), max_length=80)
                name = _text(raw.get("name"), max_length=120)
                if backend or name:
                    normalized.append({"backend": backend, "name": name})
        result[key] = normalized
    return result


def _rule_availability(
    rule: dict,
    available_categories: dict[str, bool],
    model_names: dict[str, list[str]],
    failed_categories: set[str],
) -> tuple[bool, list[str], list[str], str]:
    """Return availability plus a role/category/unknown verification scope.

    ``role`` means every required role was matched by a filename hint;
    ``category`` means at least one role could only be checked at category
    level (the API exposes no role metadata); ``unknown`` means a required
    model category could not be read at all.
    """

    missing_models: list[str] = []
    missing_categories: list[str] = []
    scopes: list[str] = []
    for role in rule["required_models"]:
        category = _MODEL_ROLE_CATEGORIES.get(role)
        if category is None:
            if role not in missing_models:
                missing_models.append(role)
            scopes.append("unknown")
            continue
        if not available_categories.get(category, False):
            if role not in missing_models:
                missing_models.append(role)
            if category not in missing_categories:
                missing_categories.append(category)
            scopes.append("unknown" if category in failed_categories else "role")
            continue
        hints = _MODEL_ROLE_FILE_HINTS.get(role)
        if hints:
            names = model_names.get(category, [])
            if not any(
                hint in name.lower()
                for name in names
                for hint in hints
            ):
                if role not in missing_models:
                    missing_models.append(role)
                scopes.append("role")
                continue
            scopes.append("role")
        else:
            scopes.append("category")

    if "unknown" in scopes:
        scope = "unknown"
    elif "category" in scopes:
        scope = "category"
    else:
        scope = "role"
    return not missing_models, missing_models, missing_categories, scope


def _catalog_actions(role: Role) -> list[dict[str, str]]:
    if role == "dev":
        return [{"label": "在编辑器查看", "href": "#/editor"}]
    return [{"label": "去实施台配置", "href": "#/impl"}]


def _model_file_names(value: Any) -> set[str]:
    """Collect model file basenames from a node's params for a doc summary."""

    found: set[str] = set()

    def walk(item: Any) -> None:
        if isinstance(item, dict):
            for key, child in item.items():
                key_text = key.lower() if isinstance(key, str) else ""
                if isinstance(child, str) and (
                    child.lower().endswith(_MODEL_EXTENSIONS)
                    or "model_path" in key_text
                    or "model_file" in key_text
                ):
                    name = os.path.basename(child.replace("\\", "/"))
                    name = _text(name, max_length=120)
                    if name:
                        found.add(name)
                else:
                    walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)

    walk(value)
    return found


def _summarize_doc(doc: Any) -> dict[str, Any] | None:
    if not isinstance(doc, dict):
        return None
    graph = doc.get("graph")
    if not isinstance(graph, dict):
        return None

    raw_nodes = graph.get("nodes")
    nodes = (
        [node for node in raw_nodes if isinstance(node, dict)]
        if isinstance(raw_nodes, list)
        else []
    )
    raw_edges = graph.get("edges")
    edges = raw_edges if isinstance(raw_edges, list) else []

    node_types: set[str] = set()
    alert_types: set[str] = set()
    model_files: set[str] = set()
    source_count = 0

    for node in nodes:
        node_type = _text(node.get("type"), max_length=80)
        if node_type:
            node_types.add(node_type)
            if node_type.endswith("source"):
                source_count += 1
        params = node.get("params")
        if not isinstance(params, dict):
            continue
        if node_type == "alert":
            rules = params.get("rules")
            if isinstance(rules, list):
                for rule in rules:
                    if not isinstance(rule, dict):
                        continue
                    rule_type = _text(rule.get("type"), max_length=120)
                    if rule_type:
                        alert_types.add(rule_type)
        model_files.update(_model_file_names(params))

    return {
        "node_count": len(nodes),
        "edge_count": len(edges),
        "node_types": sorted(node_types)[:20],
        "source_count": source_count,
        "alert_types": sorted(alert_types)[:20],
        "model_count": len(model_files),
        "model_files": sorted(model_files)[:20],
    }


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------


async def _list_alert_catalog(args: dict, ctx: ToolContext) -> ToolResult:
    if not isinstance(args, dict):
        args = {}
    payload = await ctx.backend.get_json(ALERT_CATALOG_PATH, ctx.token)
    warnings: list[dict] = []
    data: dict[str, Any] = {
        "kind": "alert_catalog",
        **_catalog_data(payload, warnings),
        "warnings": warnings,
    }
    return ToolResult(
        data=data,
        card=card(
            "algorithms",
            "告警场景目录",
            data,
            _catalog_actions(ctx.role),
        ),
    )


async def _list_algorithms(args: dict, ctx: ToolContext) -> ToolResult:
    if not isinstance(args, dict):
        args = {}
    requests = [
        ctx.backend.get_json(ALERT_CATALOG_PATH, ctx.token),
        *[
            ctx.backend.get_json(
                MODELS_PATH, ctx.token, params={"category": category}
            )
            for category in MODEL_CATEGORIES
        ],
        ctx.backend.get_json(BACKENDS_PATH, ctx.token),
    ]
    results = await asyncio.gather(*requests, return_exceptions=True)

    warnings: list[dict] = []
    raw_catalog = results[0]
    if isinstance(raw_catalog, BaseException):
        warnings.append(
            {"source": ALERT_CATALOG_PATH, "error": _error_text(raw_catalog)}
        )
        raw_catalog = {}
    catalog_data = _catalog_data(raw_catalog, warnings)

    available_categories: dict[str, bool] = {}
    model_names: dict[str, list[str]] = {}
    failed_categories: set[str] = set()
    model_entries: list[dict[str, Any]] = []
    for category, raw_models in zip(
        MODEL_CATEGORIES, results[1 : 1 + len(MODEL_CATEGORIES)]
    ):
        if isinstance(raw_models, BaseException):
            warnings.append(
                {
                    "source": f"{MODELS_PATH}?category={category}",
                    "error": _error_text(raw_models),
                }
            )
            failed_categories.add(category)
            files: list[dict[str, Any]] = []
        else:
            files = _model_files(raw_models, category, warnings)
        available = bool(files)
        available_categories[category] = available
        model_names[category] = [file["name"] for file in files]
        entry: dict[str, Any] = {
            "category": category,
            "available": available,
            "model_count": len(files),
        }
        if ctx.role == "dev":
            # Model paths/details are a dev-only capability; impl only gets the
            # availability summary above.
            entry["models"] = files
        model_entries.append(entry)

    models_endpoint_unavailable = (
        len(failed_categories) == len(MODEL_CATEGORIES)
    )
    degraded = bool(failed_categories)
    if models_endpoint_unavailable:
        warnings.append(
            {
                "source": MODELS_PATH,
                "code": "models_endpoint_unavailable",
                "error": (
                    "模型目录接口不可用（/api/v1/models 不存在或持续失败），"
                    "无法确认算法/规则可用性，不能视为可用"
                ),
            }
        )
    elif degraded:
        warnings.append(
            {
                "source": MODELS_PATH,
                "code": "models_endpoint_partial",
                "error": "部分模型目录不可用，相关规则可用性未知",
            }
        )

    raw_backends = results[1 + len(MODEL_CATEGORIES)]
    if isinstance(raw_backends, BaseException):
        warnings.append(
            {"source": BACKENDS_PATH, "error": _error_text(raw_backends)}
        )
        backends = {key: [] for key in _BACKEND_KEYS}
    else:
        backends = _backends(raw_backends, warnings)

    for category in catalog_data["categories"]:
        available_rules = 0
        category_missing_models: list[str] = []
        category_scopes: list[str] = []
        for rule in category["rules"]:
            available, missing_models, missing_categories, scope = (
                _rule_availability(
                    rule,
                    available_categories,
                    model_names,
                    failed_categories,
                )
            )
            rule["available"] = available
            rule["missing_models"] = missing_models
            rule["missing_categories"] = missing_categories
            rule["availability_scope"] = scope
            category_scopes.append(scope)
            for role in missing_models:
                if role not in category_missing_models:
                    category_missing_models.append(role)
            available_rules += int(available)
        category["available"] = available_rules == len(category["rules"])
        category["available_rule_count"] = available_rules
        category["missing_models"] = category_missing_models
        if "unknown" in category_scopes:
            category["availability_scope"] = "unknown"
        elif "category" in category_scopes:
            category["availability_scope"] = "category"
        else:
            category["availability_scope"] = "role"

    rule_count = catalog_data["rule_count"]
    available_rule_count = sum(
        category["available_rule_count"]
        for category in catalog_data["categories"]
    )
    available_model_categories = sorted(
        category
        for category in MODEL_CATEGORIES
        if available_categories[category]
    )
    missing_model_categories = sorted(
        category
        for category in MODEL_CATEGORIES
        if not available_categories[category]
    )

    data: dict[str, Any] = {
        "kind": "algorithms",
        **catalog_data,
        "models": model_entries,
        "backends": backends,
        "degraded": degraded,
        "models_endpoint_unavailable": models_endpoint_unavailable,
        "availability": "degraded" if degraded else "ok",
        "summary": {
            "model_category_count": len(MODEL_CATEGORIES),
            "available_model_categories": available_model_categories,
            "missing_model_categories": missing_model_categories,
            "rule_count": rule_count,
            "available_rule_count": available_rule_count,
            "missing_rule_count": rule_count - available_rule_count,
        },
        "warnings": warnings,
    }
    if models_endpoint_unavailable:
        data["degraded_reason"] = "models_endpoint_unavailable"
        data["reply_caveat"] = (
            "模型目录接口不可用，算法/规则可用性未知，"
            "不能声称规则或算法已受支持。"
        )
    elif degraded:
        data["degraded_reason"] = "models_endpoint_partial"
        data["reply_caveat"] = (
            "部分模型目录不可用，相关算法/规则可用性未知，"
            "不能声称这些规则已受支持。"
        )
    return ToolResult(
        data=data,
        card=card(
            "algorithms",
            "算法与模型目录",
            data,
            _catalog_actions(ctx.role),
        ),
    )


async def _list_templates(args: dict, ctx: ToolContext) -> ToolResult:
    if not isinstance(args, dict):
        args = {}
    payload = await ctx.backend.get_json(TEMPLATES_PATH, ctx.token)
    warnings: list[dict] = []
    raw_templates = (
        payload.get("templates") if isinstance(payload, dict) else None
    )
    if not isinstance(raw_templates, list):
        warnings.append(
            {"source": TEMPLATES_PATH, "error": "missing templates"}
        )
        raw_templates = []

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_templates:
        if not isinstance(raw, dict):
            continue
        name = _text(raw.get("name"), max_length=200)
        if not name or name in seen:
            continue
        seen.add(name)

        item: dict[str, Any] = {
            "name": name,
            "version": _text(raw.get("version"), max_length=80),
            "description": _text(raw.get("description"), max_length=500),
            "available": True,
        }
        if ctx.role == "dev":
            raw_doc = raw.get("doc")
            doc = _summarize_doc(raw_doc)
            if doc is None:
                try:
                    detail = await ctx.backend.get_json(
                        TEMPLATE_GET_PATH,
                        ctx.token,
                        params={"name": name},
                    )
                except BackendError as exc:
                    if exc.status == 404:
                        item["available"] = False
                        warnings.append(
                            {
                                "source": TEMPLATE_GET_PATH,
                                "name": name,
                                "error": "模板不存在或已退役",
                            }
                        )
                    else:
                        warnings.append(
                            {
                                "source": TEMPLATE_GET_PATH,
                                "name": name,
                                "error": _error_text(exc),
                            }
                        )
                else:
                    detail_doc = detail.get("doc")
                    doc = _summarize_doc(detail_doc)
                    if doc is None:
                        warnings.append(
                            {
                                "source": TEMPLATE_GET_PATH,
                                "name": name,
                                "error": "missing doc.graph",
                            }
                        )
            if doc is not None:
                item["doc"] = doc
        entries.append(item)

    data: dict[str, Any] = {
        "kind": "templates",
        "templates": entries,
        "total": len(entries),
        "warnings": warnings,
    }
    return ToolResult(
        data=data,
        card=card(
            "templates",
            "模板库",
            data,
            _catalog_actions(ctx.role),
        ),
    )


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="list_alert_catalog",
        description=(
            "列出告警场景分类、规则、严重级别和所需模型，按分类分组；"
            "用于说明告警规则类型与模型的依赖关系。"
        ),
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        roles=ALL_ROLES,
        read_only=True,
        handler=_list_alert_catalog,
    ),
    ToolSpec(
        name="list_algorithms",
        description=(
            "列出模型目录（detect/pose/action/relation）的可用性、后端能力，"
            "并按告警分类标注所需模型是可用还是缺失；不夸大缺失模型的支持。"
        ),
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        roles=ALL_ROLES,
        read_only=True,
        handler=_list_algorithms,
    ),
    ToolSpec(
        name="list_templates",
        description=(
            "列出已发布模板的名称、版本和描述；研发角色额外返回节点/规则/模型"
            "摘要，实施角色不返回原始文档或模型路径。"
        ),
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        roles=ALL_ROLES,
        read_only=True,
        handler=_list_templates,
    ),
]
