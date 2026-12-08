"""Tests for the algorithm/model catalog and template tools.

All backend calls are served by ``httpx.MockTransport``; no real server, model
file, or LLM is contacted.
"""

from __future__ import annotations

import json

import httpx

from agent.auth import hash_token
from agent.backend import BackendClient
from agent.config import AgentConfig
from agent.sessions import Session
from agent.tools import catalog as catalog_tools
from agent.tools.base import ToolContext

TOKEN = "tok-user-SECRET-0123456789"
BASE_URL = "http://backend.test:8080"
TZ = "Asia/Shanghai"

ALERT_CATALOG_PATH = "/api/v1/alert-catalog"
MODELS_PATH = "/api/v1/models"
BACKENDS_PATH = "/api/v1/backends"
TEMPLATES_PATH = "/api/v1/templates"
TEMPLATE_GET_PATH = "/api/v1/templates/get"


def make_config() -> AgentConfig:
    return AgentConfig(
        backend_url=BASE_URL,
        llm_base_url="",
        llm_api_key="",
        llm_model="",
        tz=TZ,
    )


def make_ctx(handler, role: str = "dev") -> ToolContext:
    return ToolContext(
        session=Session(
            session_id="s_test",
            token_hash=hash_token(TOKEN),
            role=role,  # type: ignore[arg-type]
            messages=[],
            context={},
            created_at=0.0,
            last_used=0.0,
        ),
        role=role,  # type: ignore[arg-type]
        token=TOKEN,
        backend=BackendClient(BASE_URL, transport=httpx.MockTransport(handler)),
        config=make_config(),
    )


def api_handler(routes: dict, *, models: dict | None = None, seen=None):
    """Serve routes; ``models`` is keyed by the ``category`` query value."""

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(
                {
                    "method": request.method,
                    "path": request.url.path,
                    "params": dict(request.url.params),
                }
            )
        if request.url.path == MODELS_PATH and models is not None:
            value = models.get(request.url.params.get("category"))
        else:
            value = routes.get(request.url.path)
        if callable(value):
            value = value(request)
        if value is None:
            return httpx.Response(404, json={"error": "not found"})
        if isinstance(value, httpx.Response):
            return value
        return httpx.Response(200, json=value)

    return handler


def tool(name: str):
    for spec in catalog_tools.TOOLS:
        if spec.name == name:
            return spec
    raise AssertionError(f"unknown tool {name}")


def alert_catalog_payload() -> dict:
    return {
        "categories": [
            {"id": "ITEM_ACTION_RECOGNITION", "label": "动作识别", "order": 4},
            {"id": "ITEM_PERSON_BEHAVIOR", "label": "人员行为", "order": 1},
        ],
        "rules": {
            "fighting": {
                "label": "打架",
                "category": "ITEM_ACTION_RECOGNITION",
                "severity": "P0",
                "required_models": ["person_behavior_det", "action"],
                "required_classes": ["person"],
                "required_labels": ["fighting"],
            },
            "person_intrusion": {
                "label": "人员入侵",
                "category": "ITEM_PERSON_BEHAVIOR",
                "severity": "P0",
                "required_models": ["person_behavior_det"],
                "required_classes": ["person"],
                "required_labels": [],
            },
        },
    }


def models_payload() -> dict:
    return {
        "detect": {
            "category": "detect",
            "dir": "/opt/models/yolo_detect",
            "files": [
                {
                    "name": "person.engine",
                    "path": "/opt/models/yolo_detect/person.engine",
                    "size": 123,
                    "mtime_ms": 2000,
                }
            ],
        },
        "pose": {"category": "pose", "dir": "/opt/models/yolo_pose", "files": []},
        "action": {
            "category": "action",
            "dir": "/opt/models/action",
            "files": [],
        },
        "relation": {
            "category": "relation",
            "dir": "/opt/models/relation",
            "files": [],
        },
    }


def backends_payload() -> dict:
    return {
        "inference": [{"backend": "tensorrt", "name": "TensorRT"}],
        "detection": [{"backend": "tensorrt", "name": "TensorRT"}],
        "pose_estimation": [],
        "action_recognition": [],
        "image_accelerator": [],
        "video_codec": [],
        "junk": "not forwarded",
    }


def template_doc() -> dict:
    return {
        "id": "tpl_1",
        "graph": {
            "nodes": [
                {
                    "id": "src1",
                    "type": "file_source",
                    "params": {"url": "rtsp://user:cam-pass@10.0.0.5/live"},
                },
                {
                    "id": "infer1",
                    "type": "detection_infer",
                    "params": {
                        "detector_config": {
                            "model_path": (
                                "/opt/models/yolo_detect/person.engine"
                            )
                        }
                    },
                },
                {
                    "id": "alert1",
                    "type": "alert",
                    "params": {"rules": [{"type": "person_intrusion"}]},
                },
            ],
            "edges": [
                {"from": "src1", "to": "infer1"},
                {"from": "infer1", "to": "alert1"},
            ],
        },
    }


def template_get_handler(details: dict, missing: set[str]):
    def handler(request: httpx.Request) -> dict | httpx.Response:
        name = request.url.params.get("name", "")
        if name in missing:
            return httpx.Response(404, json={"error": "template not found"})
        return details.get(name, {})

    return handler


# ---------------------------------------------------------------------------
# Tool specs
# ---------------------------------------------------------------------------


def test_catalog_tools_are_read_only_and_available_to_both_roles() -> None:
    names = [spec.name for spec in catalog_tools.TOOLS]
    assert names == [
        "list_alert_catalog",
        "list_algorithms",
        "list_templates",
    ]
    for spec in catalog_tools.TOOLS:
        assert spec.roles == frozenset({"dev", "impl"})
        assert spec.read_only is True
        assert spec.parameters["type"] == "object"
        assert spec.parameters["additionalProperties"] is False


# ---------------------------------------------------------------------------
# list_alert_catalog
# ---------------------------------------------------------------------------


async def test_list_alert_catalog_groups_rules_by_category_and_orders_them() -> None:
    seen: list[dict] = []
    result = await tool("list_alert_catalog").handler(
        {},
        make_ctx(
            api_handler(
                {ALERT_CATALOG_PATH: alert_catalog_payload()}, seen=seen
            )
        ),
    )

    data = result.data
    assert data["kind"] == "alert_catalog"
    assert [item["id"] for item in data["categories"]] == [
        "ITEM_PERSON_BEHAVIOR",
        "ITEM_ACTION_RECOGNITION",
    ]
    assert [item["order"] for item in data["categories"]] == [1, 4]

    person = data["categories"][0]
    assert person["label"] == "人员行为"
    assert [rule["type"] for rule in person["rules"]] == [
        "person_intrusion"
    ]
    assert person["rules"][0]["required_models"] == [
        "person_behavior_det"
    ]
    assert person["rules"][0]["required_labels"] == []

    action = data["categories"][1]
    assert [rule["type"] for rule in action["rules"]] == ["fighting"]
    assert action["rules"][0]["required_labels"] == ["fighting"]
    assert data["category_count"] == 2
    assert data["rule_count"] == 2
    assert data["warnings"] == []

    assert result.card is not None
    assert result.card["type"] == "algorithms"
    assert result.card["title"] == "告警场景目录"
    assert result.card["data"] == data
    assert [item["path"] for item in seen] == [ALERT_CATALOG_PATH]


async def test_list_alert_catalog_impl_has_no_editor_link() -> None:
    result = await tool("list_alert_catalog").handler(
        {},
        make_ctx(
            api_handler(
                {ALERT_CATALOG_PATH: alert_catalog_payload()}
            ),
            role="impl",
        ),
    )

    assert result.card is not None
    assert result.card["actions"] == [
        {"label": "去实施台配置", "href": "#/impl"}
    ]


async def test_list_alert_catalog_keeps_unknown_rule_categories() -> None:
    payload = alert_catalog_payload()
    payload["categories"] = payload["categories"][1:]
    payload["rules"]["orphan_rule"] = {
        "label": "未分类规则",
        "category": "ITEM_UNKNOWN",
        "severity": "P2",
        "required_models": [],
        "required_classes": [],
        "required_labels": [],
    }

    result = await tool("list_alert_catalog").handler(
        {}, make_ctx(api_handler({ALERT_CATALOG_PATH: payload}))
    )

    categories = {item["id"]: item for item in result.data["categories"]}
    assert "ITEM_UNKNOWN" in categories
    assert [rule["type"] for rule in categories["ITEM_UNKNOWN"]["rules"]] == [
        "orphan_rule"
    ]
    assert result.data["rule_count"] == 3


# ---------------------------------------------------------------------------
# list_algorithms
# ---------------------------------------------------------------------------


async def test_list_algorithms_marks_missing_models_unavailable() -> None:
    seen: list[dict] = []
    routes = {
        ALERT_CATALOG_PATH: alert_catalog_payload(),
        BACKENDS_PATH: backends_payload(),
    }

    result = await tool("list_algorithms").handler(
        {},
        make_ctx(api_handler(routes, models=models_payload(), seen=seen)),
    )

    data = result.data
    assert data["kind"] == "algorithms"
    models = {item["category"]: item for item in data["models"]}
    assert list(models) == ["detect", "pose", "action", "relation"]
    assert models["detect"]["available"] is True
    assert models["detect"]["model_count"] == 1
    assert models["detect"]["models"][0]["path"] == (
        "/opt/models/yolo_detect/person.engine"
    )
    for category in ("pose", "action", "relation"):
        assert models[category]["available"] is False
        assert models[category]["model_count"] == 0

    categories = {item["id"]: item for item in data["categories"]}
    person = categories["ITEM_PERSON_BEHAVIOR"]
    person_rule = person["rules"][0]
    assert person["available"] is True
    assert person["rule_count"] == 1
    assert person["available_rule_count"] == 1
    assert person_rule["available"] is True
    assert person_rule["missing_models"] == []
    assert person_rule["missing_categories"] == []

    action = categories["ITEM_ACTION_RECOGNITION"]
    fighting = action["rules"][0]
    assert action["available"] is False
    assert action["rule_count"] == 1
    assert action["available_rule_count"] == 0
    assert fighting["available"] is False
    assert fighting["missing_models"] == ["action"]
    assert fighting["missing_categories"] == ["action"]

    assert data["summary"] == {
        "model_category_count": 4,
        "available_model_categories": ["detect"],
        "missing_model_categories": ["action", "pose", "relation"],
        "rule_count": 2,
        "available_rule_count": 1,
        "missing_rule_count": 1,
    }
    assert data["backends"]["inference"] == [
        {"backend": "tensorrt", "name": "TensorRT"}
    ]
    assert "junk" not in data["backends"]
    assert data["warnings"] == []

    assert result.card is not None
    assert result.card["type"] == "algorithms"
    assert result.card["title"] == "算法与模型目录"
    labels = [action["label"] for action in result.card["actions"]]
    assert labels == ["在编辑器查看"]

    model_categories = {
        item["params"].get("category")
        for item in seen
        if item["path"] == MODELS_PATH
    }
    assert model_categories == {"detect", "pose", "action", "relation"}
    assert [item["path"] for item in seen].count(MODELS_PATH) == 4
    assert {item["path"] for item in seen} == {
        ALERT_CATALOG_PATH,
        MODELS_PATH,
        BACKENDS_PATH,
    }


async def test_list_algorithms_impl_hides_model_paths_and_editor_link() -> None:
    routes = {
        ALERT_CATALOG_PATH: alert_catalog_payload(),
        BACKENDS_PATH: backends_payload(),
    }

    result = await tool("list_algorithms").handler(
        {},
        make_ctx(
            api_handler(routes, models=models_payload()), role="impl"
        ),
    )

    text = json.dumps(result.data, ensure_ascii=False)
    assert "/opt/models" not in text
    assert "person.engine" not in text
    for entry in result.data["models"]:
        assert set(entry) == {"category", "available", "model_count"}

    assert result.card is not None
    assert result.card["type"] == "algorithms"
    assert result.card["actions"] == [
        {"label": "去实施台配置", "href": "#/impl"}
    ]
    assert "/opt/models" not in json.dumps(
        result.card, ensure_ascii=False
    )


async def test_list_algorithms_model_endpoint_failure_is_unavailable() -> None:
    models = models_payload()
    models["detect"] = httpx.Response(500, json={"error": "scan failed"})
    routes = {
        ALERT_CATALOG_PATH: alert_catalog_payload(),
        BACKENDS_PATH: backends_payload(),
    }

    result = await tool("list_algorithms").handler(
        {}, make_ctx(api_handler(routes, models=models), role="impl")
    )

    data = result.data
    model_by_category = {
        item["category"]: item for item in data["models"]
    }
    assert model_by_category["detect"]["available"] is False
    categories = {item["id"]: item for item in data["categories"]}
    person_rule = categories["ITEM_PERSON_BEHAVIOR"]["rules"][0]
    assert person_rule["available"] is False
    assert person_rule["missing_models"] == ["person_behavior_det"]
    assert person_rule["availability_scope"] == "unknown"
    assert data["degraded"] is True
    assert data["models_endpoint_unavailable"] is False
    assert any(
        warning["source"].startswith(MODELS_PATH)
        and "500" in warning["error"]
        for warning in data["warnings"]
    )


async def test_list_algorithms_missing_models_endpoint_is_explicitly_degraded() -> None:
    routes = {
        ALERT_CATALOG_PATH: alert_catalog_payload(),
        BACKENDS_PATH: backends_payload(),
    }

    result = await tool("list_algorithms").handler(
        {}, make_ctx(api_handler(routes, models={}), role="impl")
    )

    data = result.data
    assert data["models_endpoint_unavailable"] is True
    assert data["degraded"] is True
    assert data["availability"] == "degraded"
    assert data["degraded_reason"] == "models_endpoint_unavailable"
    assert "可用性未知" in data["reply_caveat"]
    assert data["summary"]["available_rule_count"] == 0
    for category in data["categories"]:
        assert category["available"] is False
        for rule in category["rules"]:
            assert rule["available"] is False
    assert any(
        warning.get("code") == "models_endpoint_unavailable"
        for warning in data["warnings"]
    )
    assert result.card is not None
    assert result.card["data"]["models_endpoint_unavailable"] is True


def scene_rule_catalog() -> dict:
    payload = alert_catalog_payload()
    payload["categories"].append(
        {"id": "ITEM_SCENE", "label": "场景", "order": 5}
    )
    payload["rules"]["discover_fire"] = {
        "label": "发现火焰",
        "category": "ITEM_SCENE",
        "severity": "P0",
        "required_models": ["scene_det"],
        "required_classes": ["fire"],
        "required_labels": [],
    }
    return payload


async def test_list_algorithms_does_not_treat_an_unrelated_model_as_rule_support() -> None:
    routes = {
        ALERT_CATALOG_PATH: scene_rule_catalog(),
        BACKENDS_PATH: backends_payload(),
    }
    models = models_payload()
    # detect has a person model, but no scene model: the scene_det rule is not
    # supported by any specific role/file even though the category is present.
    result = await tool("list_algorithms").handler(
        {}, make_ctx(api_handler(routes, models=models), role="impl")
    )

    data = result.data
    scene = {
        item["id"]: item for item in data["categories"]
    }["ITEM_SCENE"]
    rule = scene["rules"][0]
    assert scene["available"] is False
    assert rule["available"] is False
    assert rule["missing_models"] == ["scene_det"]
    assert rule["availability_scope"] == "role"
    assert "scene_det" in scene["missing_models"]

    # A concrete scene file upgrades the same rule to role-level availability.
    models["detect"]["files"].append(
        {
            "name": "scene_nms.engine",
            "path": "/opt/models/yolo_detect/scene_nms.engine",
            "size": 1,
            "mtime_ms": 2000,
        }
    )
    upgraded = await tool("list_algorithms").handler(
        {}, make_ctx(api_handler(routes, models=models), role="impl")
    )
    upgraded_scene = {
        item["id"]: item for item in upgraded.data["categories"]
    }["ITEM_SCENE"]
    assert upgraded_scene["rules"][0]["available"] is True
    assert upgraded_scene["rules"][0]["availability_scope"] == "role"


# ---------------------------------------------------------------------------
# list_templates
# ---------------------------------------------------------------------------


async def test_list_templates_impl_lacks_doc_and_model_paths() -> None:
    seen: list[dict] = []
    routes = {
        TEMPLATES_PATH: {
            "templates": [
                {
                    "name": "周界入侵",
                    "version": "3",
                    "description": "周界入侵模板",
                    "doc": template_doc(),
                }
            ]
        }
    }

    result = await tool("list_templates").handler(
        {},
        make_ctx(api_handler(routes, seen=seen), role="impl"),
    )

    data = result.data
    assert data["kind"] == "templates"
    assert data["total"] == 1
    assert data["templates"] == [
        {
            "name": "周界入侵",
            "version": "3",
            "description": "周界入侵模板",
            "available": True,
        }
    ]
    text = json.dumps(result.data, ensure_ascii=False)
    for forbidden in ("doc", "graph", "/opt/models", "person.engine"):
        assert forbidden not in text
    assert [item["path"] for item in seen] == [TEMPLATES_PATH]

    assert result.card is not None
    assert result.card["type"] == "templates"
    assert result.card["title"] == "模板库"
    assert result.card["actions"] == [
        {"label": "去实施台配置", "href": "#/impl"}
    ]


async def test_list_templates_dev_includes_doc_summary() -> None:
    seen: list[dict] = []
    names = ["周界入侵", "消防通道"]
    details = {
        name: {
            "name": name,
            "version": "3",
            "description": "模板描述",
            "doc": template_doc(),
            "overrides": {},
        }
        for name in names
    }
    routes = {
        TEMPLATES_PATH: {
            "templates": [
                {"name": name, "version": "3", "description": "模板描述"}
                for name in names
            ]
        },
        TEMPLATE_GET_PATH: template_get_handler(details, set()),
    }

    result = await tool("list_templates").handler(
        {}, make_ctx(api_handler(routes, seen=seen))
    )

    data = result.data
    assert data["total"] == 2
    for item in data["templates"]:
        assert item["available"] is True
        doc = item["doc"]
        assert doc["node_count"] == 3
        assert doc["edge_count"] == 2
        assert doc["node_types"] == [
            "alert",
            "detection_infer",
            "file_source",
        ]
        assert doc["source_count"] == 1
        assert doc["alert_types"] == ["person_intrusion"]
        assert doc["model_count"] == 1
        assert doc["model_files"] == ["person.engine"]
        assert "graph" not in doc

    text = json.dumps(result.data, ensure_ascii=False)
    for forbidden in ("/opt/models", "cam-pass", "user:pass"):
        assert forbidden not in text
    get_calls = {
        item["params"].get("name")
        for item in seen
        if item["path"] == TEMPLATE_GET_PATH
    }
    assert get_calls == set(names)

    assert result.card is not None
    assert result.card["type"] == "templates"
    labels = [action["label"] for action in result.card["actions"]]
    assert labels == ["在编辑器查看"]


async def test_list_templates_marks_retired_template_unavailable() -> None:
    routes = {
        TEMPLATES_PATH: {
            "templates": [
                {"name": "可用模板", "version": "1", "description": "ok"},
                {"name": "退役模板", "version": "1", "description": "old"},
            ]
        },
        TEMPLATE_GET_PATH: template_get_handler(
            {
                "可用模板": {
                    "name": "可用模板",
                    "doc": template_doc(),
                    "overrides": {},
                }
            },
            {"退役模板"},
        ),
    }

    result = await tool("list_templates").handler(
        {}, make_ctx(api_handler(routes))
    )

    templates = {item["name"]: item for item in result.data["templates"]}
    assert templates["可用模板"]["available"] is True
    assert "doc" in templates["可用模板"]
    assert templates["退役模板"]["available"] is False
    assert "doc" not in templates["退役模板"]
    assert any(
        warning.get("name") == "退役模板"
        for warning in result.data["warnings"]
    )
