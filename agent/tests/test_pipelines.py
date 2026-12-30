"""Tests for pipeline list/detail/selfcheck tools, cards, and role scoping.

All backend calls are mocked; no real backend, server, or LLM is used.
"""

from __future__ import annotations

import json

import httpx

from agent.auth import hash_token
from agent.backend import BackendClient
from agent.config import AgentConfig
from agent.redact import redact_text, sanitize_url
from agent.sessions import Session
from agent.tools import pipelines as pipeline_tools
from agent.tools.base import ToolContext, ToolResult

TOKEN = "tok-user-SECRET-0123456789"
BASE_URL = "http://backend.test:8080"

LIST_PATH = "/api/v1/pipeline/list"
STATUS_PATH = "/api/v1/pipeline/status"
CONFIG_PATH = "/api/v1/pipeline/get-config"
METRICS_PATH = "/api/v1/metrics"
SELFCHECK_PATH = "/api/v1/selfcheck"


def make_config() -> AgentConfig:
    return AgentConfig(
        backend_url=BASE_URL,
        llm_base_url="",
        llm_api_key="",
        llm_model="",
    )


def make_ctx(
    handler=None,
    role: str = "dev",
    *,
    backend=None,
) -> ToolContext:
    if backend is None:
        backend = BackendClient(
            BASE_URL, transport=httpx.MockTransport(handler)
        )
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
        backend=backend,
        config=make_config(),
    )


def route_handler(routes: dict, seen: list[dict] | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(
                {
                    "method": request.method,
                    "path": request.url.path,
                    "params": dict(request.url.params),
                }
            )
        value = routes.get(request.url.path)
        if value is None:
            return httpx.Response(404, json={"error": "not found"})
        if isinstance(value, httpx.Response):
            return value
        return httpx.Response(200, json=value)

    return handler


def tool(name: str):
    return next(spec for spec in pipeline_tools.TOOLS if spec.name == name)


def detail_config() -> dict:
    return {
        "id": "p1",
        "api_key": "sk-config-TOP-SECRET",
        "graph": {
            "nodes": [
                {
                    "id": "src1",
                    "type": "rtsp_source",
                    "params": {
                        "url": "rtsp://admin:cam-pass@10.0.0.5:554/live?token=tok-query"
                    },
                },
                {
                    "id": "infer1",
                    "type": "detection_infer",
                    "params": {
                        "model_path": "/opt/models/yolo.engine",
                        "model_class_names": ["person"],
                        "api_key": "sk-model-SECRET",
                    },
                },
                {
                    "id": "alert1",
                    "type": "alert",
                    "params": {
                        "rules": [
                            {
                                "type": "person_intrusion",
                                "params": {
                                    "name": "闯入",
                                    "rule_zones": [{"x": 1}],
                                    "api_key": "sk-rule-SECRET",
                                },
                            }
                        ]
                    },
                },
                {
                    "id": "sink1",
                    "type": "rtmp_sink",
                    "params": {
                        "output_url": "rtmp://pushuser:pushpass@live.example/live/p1"
                    },
                },
                {
                    "id": "evid1",
                    "type": "evidence_recorder",
                    "params": {
                        "output_dir": "./evidence",
                        "snapshot": {"output_dir": "./evidence/snapshots"},
                    },
                },
            ],
            "edges": [{"from": "src1", "to": "infer1"}],
        },
    }


class FakeBackend:
    """Records every selfcheck call, including its explicit timeout."""

    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls: list[dict] = []

    async def get_json(self, path, token, params=None, timeout_s=None):
        self.calls.append(
            {
                "path": path,
                "token": token,
                "params": dict(params or {}),
                "timeout_s": timeout_s,
            }
        )
        return dict(self.payload)


# ---------------------------------------------------------------------------
# list_pipelines
# ---------------------------------------------------------------------------


async def test_list_pipelines_normalizes_sync_items_and_metrics() -> None:
    routes = {
        LIST_PATH: {
            "pipelines": [
                {
                    "id": "p1",
                    "running": True,
                    "play_url": "http://host/live/p1.m3u8",
                }
            ]
        },
        METRICS_PATH: {
            "pipelines": {"p1": [{"fps": 12.5}, {"fps": 0.0}]},
            "encoder": {
                "hw_pipelines": ["p1"],
                "fallback_pipelines": [],
                "hw_used": 1,
                "hw_limit": 12,
            },
        },
    }

    result = await tool("list_pipelines").handler(
        {}, make_ctx(route_handler(routes), role="impl")
    )

    assert result.data["total"] == 1
    assert result.data["running"] == 1
    assert result.data["stopped"] == 0
    assert result.data["problem_pipelines"] == []
    item = result.data["pipelines"][0]
    assert item["id"] == "p1"
    assert item["state"] == "running"
    assert item["running"] is True
    assert item["play_url"] == "http://host/live/p1.m3u8"
    assert item["fps"] == 12.5
    assert item["encoder"] == "hw"
    assert result.card is not None
    assert result.card["type"] == "pipelines"
    assert result.card["title"] == "管线列表"
    labels = [action["label"] for action in result.card["actions"]]
    assert "在编辑器打开" not in labels
    assert {"实施台", "大屏", "告警"} <= set(labels)


async def test_list_pipelines_prefers_rtmp_sink_fps_over_source_max() -> None:
    routes = {
        LIST_PATH: {"pipelines": [{"id": "p1", "running": True}]},
        METRICS_PATH: {
            "pipelines": {
                "p1": [
                    {"node_name": "src1", "type": "file_source", "fps": 25.0},
                    {"node_name": "sink1", "type": "rtmp_sink", "fps": 0.0},
                ]
            }
        },
    }

    result = await tool("list_pipelines").handler(
        {}, make_ctx(route_handler(routes))
    )

    item = result.data["pipelines"][0]
    assert item["fps"] == 0.0
    assert item["problem_reasons"] == ["fps_zero"]
    assert result.data["problem_pipelines"] == ["p1"]


async def test_list_pipelines_async_load_failed_keeps_sanitized_last_error() -> None:
    routes = {
        LIST_PATH: {
            "pipelines": [
                {
                    "id": "p1",
                    "state": "load_failed",
                    "running": False,
                    "last_error": (
                        "连接 rtsp://admin:pw@cam.local:554/live 失败 "
                        "(token=abc123)"
                    ),
                }
            ]
        },
        METRICS_PATH: {"pipelines": {"p1": [{"fps": 0.0}]}},
    }

    result = await tool("list_pipelines").handler(
        {}, make_ctx(route_handler(routes))
    )

    assert result.data["load_failed"] == 1
    assert result.data["problem_pipelines"] == ["p1"]
    problem = result.data["problems"][0]
    assert "load_failed" in problem["reasons"]
    assert "last_error" in problem["reasons"]
    assert "fps_zero" in problem["reasons"]
    text = json.dumps(result.data, ensure_ascii=False)
    assert "admin:pw" not in text
    assert "abc123" not in text
    assert "***@cam.local" in problem["last_error"]


async def test_list_pipelines_handles_missing_and_malformed_payloads() -> None:
    routes = {
        LIST_PATH: {
            "pipelines": [
                None,
                "bad",
                {"id": None},
                {"id": "p1", "state": 7, "running": "yes"},
            ]
        },
        METRICS_PATH: {},
    }

    result = await tool("list_pipelines").handler(
        {}, make_ctx(route_handler(routes))
    )

    assert result.data["total"] == 1
    assert result.data["other"] == 1
    item = result.data["pipelines"][0]
    assert item["id"] == "p1"
    assert item["state"] == "unknown"
    assert item["running"] is None
    assert item["problem_reasons"] == []

    routes[LIST_PATH] = {}
    result = await tool("list_pipelines").handler(
        {}, make_ctx(route_handler(routes))
    )
    assert result.data["total"] == 0
    assert result.data["pipelines"] == []


# ---------------------------------------------------------------------------
# get_pipeline_detail
# ---------------------------------------------------------------------------


async def test_pipeline_detail_impl_hides_model_paths_graph_and_secrets() -> None:
    seen: list[dict] = []
    routes = {
        STATUS_PATH: {"id": "p1", "running": True},
        CONFIG_PATH: detail_config(),
        METRICS_PATH: {"pipelines": {"p1": [
            {"type": "rtmp_sink", "stream_state": "reconnecting", "reconnect_attempts": 4},
        ]}},
    }

    result = await tool("get_pipeline_detail").handler(
        {"pipeline_id": "p1"},
        make_ctx(route_handler(routes, seen), role="impl"),
    )

    text = json.dumps(result.data, ensure_ascii=False)
    assert result.data["id"] == "p1"
    assert result.data["running"] is True
    assert result.data["state"] == "running"
    assert "graph" not in result.data
    assert "model_path" not in result.data
    assert "model_path" not in text
    assert "api_key" not in text
    assert "rules" not in result.data
    assert "models" not in result.data
    for secret in (
        "sk-config-TOP-SECRET",
        "sk-model-SECRET",
        "sk-rule-SECRET",
        "cam-pass",
        "pushpass",
        "tok-query",
    ):
        assert secret not in text
    assert result.data["sources"][0]["url"] == (
        "rtsp://***@10.0.0.5:554/live?token=***"
    )
    assert result.data["push"] == {
        "enabled": True,
        "output_url": "rtmp://***@live.example/live/p1",
    }
    assert result.data["evidence_dirs"] == ["./evidence", "./evidence/snapshots"]
    assert result.data["rule_count"] == 1
    assert result.data["model_count"] == 1
    assert result.card is not None
    assert result.card["type"] == "pipeline_detail"
    labels = [action["label"] for action in result.card["actions"]]
    assert "在编辑器打开" not in labels

    methods = {(item["method"], item["path"]) for item in seen}
    assert ("POST", STATUS_PATH) in methods
    assert ("GET", CONFIG_PATH) in methods
    assert next(r for r in seen if r["path"] == CONFIG_PATH)["params"]["deployed"] == "1"
    assert result.data["streams"][0]["reconnect_attempts"] == 4
    assert "stream_reconnecting" in result.data["problem_reasons"]


async def test_pipeline_detail_dev_includes_rules_and_model_paths_without_keys() -> None:
    routes = {
        STATUS_PATH: {"id": "p1", "state": "running", "running": True},
        CONFIG_PATH: detail_config(),
    }

    result = await tool("get_pipeline_detail").handler(
        {"pipeline_id": "p1"},
        make_ctx(route_handler(routes), role="dev"),
    )

    text = json.dumps(result.data, ensure_ascii=False)
    assert result.data["models"] == [
        {
            "node": "infer1",
            "type": "detection_infer",
            "model_path": "/opt/models/yolo.engine",
        }
    ]
    assert result.data["rules"][0]["type"] == "person_intrusion"
    assert result.data["rules"][0]["name"] == "闯入"
    assert result.data["rules"][0]["node"] == "alert1"
    assert "api_key" not in result.data["rules"][0]["params"]
    assert "api_key" not in text
    for secret in ("sk-config-TOP-SECRET", "sk-model-SECRET", "sk-rule-SECRET"):
        assert secret not in text
    assert "cam-pass" not in text
    assert "pushpass" not in text
    assert "graph" not in result.data
    labels = [action["label"] for action in result.card["actions"]]
    assert "在编辑器打开" in labels


async def test_pipeline_detail_uses_standard_evidence_node_and_list_play_url() -> None:
    config = {
        "id": "p1",
        "graph": {
            "nodes": [
                {
                    "id": "src1",
                    "type": "file_source",
                    "params": {"url": "file:///data/input.mp4"},
                },
                {
                    "id": "evid1",
                    "type": "evidence",
                    "params": {
                        "video": {"output_dir": "./evidence/videos"},
                        "snapshot": {"output_dir": "./evidence/snapshots"},
                    },
                },
            ],
            "edges": [],
        },
    }
    routes = {
        STATUS_PATH: {"id": "p1", "running": True},
        CONFIG_PATH: config,
        LIST_PATH: {
            "pipelines": [
                {
                    "id": "p1",
                    "running": True,
                    "play_url": "http://host/live/p1.m3u8",
                    "evidence_dirs": ["./evidence", "./evidence/videos"],
                }
            ]
        },
    }

    result = await tool("get_pipeline_detail").handler(
        {"pipeline_id": "p1"}, make_ctx(route_handler(routes))
    )

    # /pipeline/status does not carry play_url; the list is the real source.
    assert result.data["play_url"] == "http://host/live/p1.m3u8"
    # Standard `evidence` nodes store video.output_dir/snapshot.output_dir.
    # List-provided dirs come first and duplicates are removed.
    assert result.data["evidence_dirs"] == [
        "./evidence",
        "./evidence/videos",
        "./evidence/snapshots",
    ]


async def test_pipeline_detail_degrades_when_config_is_missing() -> None:
    routes = {
        STATUS_PATH: {"id": "p1", "running": True},
        CONFIG_PATH: httpx.Response(
            404, json={"error": "config not found", "id": "p1"}
        ),
        LIST_PATH: {
            "pipelines": [
                {
                    "id": "p1",
                    "running": True,
                    "play_url": "http://host/live/p1.m3u8",
                    "evidence_dirs": ["./evidence"],
                }
            ]
        },
    }

    result = await tool("get_pipeline_detail").handler(
        {"pipeline_id": "p1"}, make_ctx(route_handler(routes))
    )

    assert result.card is not None
    assert result.data["id"] == "p1"
    assert result.data["running"] is True
    assert result.data["state"] == "running"
    assert result.data["play_url"] == "http://host/live/p1.m3u8"
    assert result.data["sources"] == []
    assert result.data["evidence_dirs"] == ["./evidence"]
    assert any(
        warning["source"] == CONFIG_PATH for warning in result.data["warnings"]
    )


async def test_pipeline_detail_requires_a_pipeline_id() -> None:
    seen: list[dict] = []
    routes = {STATUS_PATH: {"id": "p1", "running": True}, CONFIG_PATH: {}}
    handler = tool("get_pipeline_detail").handler

    for args in ({}, {"pipeline_id": ""}, {"pipeline_id": "   "}, {"pipeline_id": 5}):
        result = await handler(args, make_ctx(route_handler(routes, seen)))
        assert isinstance(result, ToolResult)
        assert "error" in result.data
        assert result.card is None

    assert seen == []


# ---------------------------------------------------------------------------
# selfcheck_pipeline
# ---------------------------------------------------------------------------


SELFCHECK_PAYLOAD = {
    "id": "p1",
    "checks": [
        {"key": "state", "label": "运行状态", "level": "ok", "detail": "running"},
        {
            "key": "model",
            "label": "引擎/模型",
            "level": "ok",
            "detail": "/opt/models/yolo.engine 1 个模型文件齐全",
        },
        {
            "key": "source",
            "label": "拉流地址",
            "level": "ok",
            "detail": "TCP 可连接: cam.local:554",
        },
    ],
}


async def test_selfcheck_returns_card_and_uses_a_ten_second_timeout() -> None:
    backend = FakeBackend(SELFCHECK_PAYLOAD)

    result = await tool("selfcheck_pipeline").handler(
        {"pipeline_id": "p1"}, make_ctx(backend=backend, role="dev")
    )

    assert len(backend.calls) == 1
    call = backend.calls[0]
    assert call["path"] == SELFCHECK_PATH
    assert call["token"] == TOKEN
    assert call["params"] == {"id": "p1"}
    assert call["timeout_s"] == 10.0
    assert result.data["id"] == "p1"
    assert len(result.data["checks"]) == 3
    assert result.data["counts"] == {"ok": 3, "warn": 0, "err": 0, "idle": 0}
    assert result.card is not None
    assert result.card["type"] == "selfcheck"
    assert result.card["title"] == "自检结果：p1"
    labels = [action["label"] for action in result.card["actions"]]
    assert "在编辑器打开" in labels


async def test_selfcheck_impl_hides_model_path_details() -> None:
    backend = FakeBackend(SELFCHECK_PAYLOAD)

    result = await tool("selfcheck_pipeline").handler(
        {"pipeline_id": "p1"}, make_ctx(backend=backend, role="impl")
    )

    text = json.dumps(result.data, ensure_ascii=False)
    assert "/opt/models" not in text
    model_check = next(item for item in result.data["checks"] if item["key"] == "model")
    assert model_check["level"] == "ok"
    assert model_check["detail"] != "/opt/models/yolo.engine 1 个模型文件齐全"
    labels = [action["label"] for action in result.card["actions"]]
    assert "在编辑器打开" not in labels
    assert {"实施台", "大屏", "告警"} <= set(labels)


async def test_selfcheck_runs_at_most_once_per_chat_turn() -> None:
    backend = FakeBackend(SELFCHECK_PAYLOAD)
    ctx = make_ctx(backend=backend)
    handler = tool("selfcheck_pipeline").handler

    first = await handler({"pipeline_id": "p1"}, ctx)
    second = await handler({"pipeline_id": "p2"}, ctx)

    assert first.card is not None
    assert "error" in second.data
    assert second.card is None
    assert len(backend.calls) == 1

    # A fresh ToolContext is a fresh chat turn, so the limit resets.
    next_turn = await handler({"pipeline_id": "p1"}, make_ctx(backend=backend))
    assert next_turn.card is not None
    assert len(backend.calls) == 2


async def test_selfcheck_requires_a_pipeline_id() -> None:
    backend = FakeBackend(SELFCHECK_PAYLOAD)

    result = await tool("selfcheck_pipeline").handler(
        {}, make_ctx(backend=backend)
    )

    assert "error" in result.data
    assert result.card is None
    assert backend.calls == []


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------


def test_sanitizers_mask_userinfo_tokens_and_api_keys() -> None:
    url = sanitize_url(
        "rtsp://admin:pw@cam.local:554/live?token=abc&t=media-token&mode=1"
    )
    assert url == "rtsp://***@cam.local:554/live?token=***&t=***&mode=1"
    text = redact_text(
        "Bearer abc.def password=hunter2 sk-live-SECRET123"
    )
    assert "abc.def" not in text
    assert "hunter2" not in text
    assert "SECRET123" not in text


def test_pipeline_tools_export_expected_specs() -> None:
    names = {spec.name for spec in pipeline_tools.TOOLS}
    assert names == {"list_pipelines", "get_pipeline_detail", "selfcheck_pipeline"}
    for spec in pipeline_tools.TOOLS:
        assert spec.read_only is True
        assert spec.roles == frozenset({"dev", "impl"})
        assert spec.parameters["type"] == "object"
        assert callable(spec.handler)

    for name in ("get_pipeline_detail", "selfcheck_pipeline"):
        spec = tool(name)
        assert spec.parameters["required"] == ["pipeline_id"]
        assert spec.parameters["properties"]["pipeline_id"]["type"] == "string"
    assert tool("list_pipelines").parameters["properties"] == {}


def test_overview_reports_stalled_source_even_if_sink_still_has_frames() -> None:
    data = pipeline_tools.pipeline_overview(
        {"pipelines": [{"id": "p", "running": True}]},
        {"pipelines": {"p": [
            {"type": "rtsp_source", "stream_state": "stalled", "last_packet_age_ms": 3200},
            {"type": "rtmp_sink", "stream_state": "connected", "fps": 25},
        ]}}, [],
    )
    assert data["problem_pipelines"] == ["p"]
    assert data["problems"][0]["reasons"] == ["stream_stalled"]
    assert data["problems"][0]["streams"][0]["last_packet_age_ms"] == 3200


async def test_diagnostics_use_only_requested_pipeline_and_valid_samples() -> None:
    result = await tool("get_pipeline_detail").handler(
        {"pipeline_id": "p1"},
        make_ctx(route_handler({
            STATUS_PATH: {"id": "p1", "running": True},
            CONFIG_PATH: detail_config(),
            METRICS_PATH: {
                "pipelines": {"p1": [
                    {"stream_state": "recovering", "type": "rtsp_source"},
                    {"type": "rtmp_sink", "stream_state": "connected",
                     "total_packets": 75, "dropped_packets": 25},
                ]},
                "encoder": {"fallback_pipelines": ["p1"]},
                "inference": {"nodes": [
                    {"node": "private", "pipeline": "p2"},
                    {"node": "det", "pipeline": "p1", "actual_fps": 3, "target_fps": 10,
                     "infer_count": 100, "latency_ms": -1},
                ]},
            },
        }), role="impl"),
    )
    assert "stream_recovering" in result.data["problem_reasons"]
    assert result.data["streams"][1]["drop_percent"] == 25
    assert result.data["inference"] == [
        {"node": "det", "actual_fps": 3, "target_fps": 10, "infer_count": 100}
    ]
    assert len(result.data["diagnostics"]) == 4


async def test_inference_headroom_is_not_a_shortfall_when_source_is_slower() -> None:
    result = await tool("get_pipeline_detail").handler(
        {"pipeline_id": "p1"},
        make_ctx(route_handler({
            STATUS_PATH: {"id": "p1", "running": True},
            CONFIG_PATH: detail_config(),
            METRICS_PATH: {
                "pipelines": {"p1": []},
                "inference": {"nodes": [
                    {"node": "det", "pipeline": "p1", "actual_fps": 25, "target_fps": 95,
                     "admitted_fps": 25, "skip_fps": 0, "infer_count": 100,
                     "ingress_samples": 100, "ingress_p95_ms": 19.4},
                ]},
            },
        }), role="impl"),
    )
    assert result.data["inference"][0]["ingress_p95_ms"] == 19.4
    assert not any("80%" in hint for hint in result.data.get("diagnostics", []))
