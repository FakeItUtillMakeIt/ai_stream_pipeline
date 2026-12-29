"""Tests for the situation and system-health tools and their cards.

Every backend call is served by ``httpx.MockTransport``; no real server, model,
or LLM is contacted.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest

from agent.auth import hash_token
from agent.backend import BackendClient, BackendError
from agent.cards import card, role_actions
from agent.config import AgentConfig
from agent.sessions import Session
from agent.tools import system as system_tools
from agent.tools.base import ToolContext, ToolResult

TOKEN = "tok-user-SECRET-0123456789"
BASE_URL = "http://backend.test:8080"
TZ = "Asia/Shanghai"

HEALTH_PATH = "/health"
LIST_PATH = "/api/v1/pipeline/list"
METRICS_PATH = "/api/v1/metrics"
HISTORY_STATS_PATH = "/api/v1/alerts/history/stats"
RECENT_PATH = "/api/v1/alerts/recent"


def make_config(tz: str = TZ) -> AgentConfig:
    return AgentConfig(
        backend_url=BASE_URL,
        llm_base_url="",
        llm_api_key="",
        llm_model="",
        tz=tz,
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


def route_handler(routes: dict, seen: list[dict] | None = None):
    """Serve canned JSON per path; unknown paths become a 404."""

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


def situation_routes(
    pipelines,
    *,
    metrics=None,
    stats=None,
    recent=None,
    health=None,
) -> dict:
    return {
        HEALTH_PATH: health
        or {
            "status": "healthy",
            "mode": "sync",
            "checks": {"mediamtx_hls": True, "mediamtx_rtmp": True},
        },
        LIST_PATH: {"pipelines": pipelines},
        METRICS_PATH: metrics if metrics is not None else {},
        HISTORY_STATS_PATH: stats
        if stats is not None
        else {"total": 0, "by_status": {}, "truncated": False},
        RECENT_PATH: recent if recent is not None else {},
    }


def tool(name: str):
    return next(spec for spec in system_tools.TOOLS if spec.name == name)


# ---------------------------------------------------------------------------
# get_situation
# ---------------------------------------------------------------------------


async def test_situation_sync_list_counts_running_without_state() -> None:
    seen: list[dict] = []
    routes = situation_routes(
        [{"id": "p1", "running": True, "play_url": "http://host/live/p1.m3u8"}],
        metrics={"pipelines": {"p1": [{"fps": 24.0}]}},
        stats={"total": 4, "by_status": {"new": 3, "ack": 1}, "truncated": False},
    )

    result = await tool("get_situation").handler(
        {}, make_ctx(route_handler(routes, seen))
    )

    assert isinstance(result, ToolResult)
    assert result.data["total"] == 1
    assert result.data["running"] == 1
    assert result.data["stopped"] == 0
    assert result.data["load_failed"] == 0
    assert result.data["problem_pipelines"] == []
    assert result.data["alerts_today"] == 4
    assert result.data["alerts_by_status"] == {"new": 3, "ack": 1}
    assert result.card is not None
    assert result.card["type"] == "situation"
    assert result.card["title"] == "在线态势"
    assert result.card["data"] == result.data

    paths = [item["path"] for item in seen]
    assert HISTORY_STATS_PATH in paths
    assert "/api/v1/alerts/stats" not in paths
    stats_call = next(item for item in seen if item["path"] == HISTORY_STATS_PATH)
    from_ms = int(stats_call["params"]["from"])
    to_ms = int(stats_call["params"]["to"])
    assert 0 < from_ms <= to_ms
    local_start = datetime.fromtimestamp(from_ms / 1000, ZoneInfo(TZ))
    assert (
        local_start.hour,
        local_start.minute,
        local_start.second,
        local_start.microsecond,
    ) == (0, 0, 0, 0)
    assert to_ms - from_ms < 31 * 86400 * 1000


async def test_situation_async_load_failed_is_a_problem() -> None:
    routes = situation_routes(
        [
            {
                "id": "p1",
                "state": "load_failed",
                "running": False,
                "last_error": "模型加载失败",
            }
        ]
    )

    result = await tool("get_situation").handler(
        {}, make_ctx(route_handler(routes), role="impl")
    )

    assert result.data["running"] == 0
    assert result.data["stopped"] == 0
    assert result.data["load_failed"] == 1
    assert result.data["problem_pipelines"] == ["p1"]
    assert result.data["problems"][0]["id"] == "p1"
    assert "load_failed" in result.data["problems"][0]["reasons"]
    assert result.data["problems"][0]["last_error"] == "模型加载失败"


async def test_situation_flags_stopped_and_zero_fps_pipelines() -> None:
    routes = situation_routes(
        [
            {"id": "p1", "running": False},
            {"id": "p2", "running": True},
        ],
        metrics={"pipelines": {"p1": [], "p2": [{"fps": 0.0}, {"fps": 0.0}]}},
    )

    result = await tool("get_situation").handler(
        {}, make_ctx(route_handler(routes))
    )

    assert result.data["running"] == 1
    assert result.data["stopped"] == 1
    problems = {item["id"]: item for item in result.data["problems"]}
    assert set(problems) == {"p1", "p2"}
    assert "stopped" in problems["p1"]["reasons"]
    assert "fps_zero" in problems["p2"]["reasons"]
    assert result.data["problem_pipelines"] == ["p2", "p1"]


async def test_situation_survives_malformed_and_async_transitional_items() -> None:
    routes = situation_routes(
        [
            None,
            "not-an-item",
            {"running": True},
            {"id": "p1", "state": "starting", "running": False},
            {"id": "p2", "state": 7, "running": "yes"},
        ]
    )

    result = await tool("get_situation").handler(
        {}, make_ctx(route_handler(routes))
    )

    # Only the two items with an id are usable; "starting" must not be
    # mislabelled as stopped, and a non-string state must not crash.
    assert result.data["total"] == 2
    assert result.data["running"] == 0
    assert result.data["stopped"] == 0
    assert result.data["load_failed"] == 0
    assert result.data["other"] == 2
    assert result.data["problem_pipelines"] == []


async def test_situation_handles_pipelines_payload_that_is_not_a_list() -> None:
    routes = situation_routes([])
    routes[LIST_PATH] = {"pipelines": "bad"}

    result = await tool("get_situation").handler(
        {}, make_ctx(route_handler(routes))
    )

    assert result.data["total"] == 0
    assert result.data["running"] == 0
    assert result.data["problem_pipelines"] == []


async def test_situation_recent_alerts_top_five_newest_first() -> None:
    recent = {
        f"p{i}": {
            "ts": 1000 + i,
            "type": "person_intrusion",
            "level": "warn",
            "count24h": i,
        }
        for i in range(6)
    }
    routes = situation_routes([], recent=recent)

    result = await tool("get_situation").handler(
        {}, make_ctx(route_handler(routes))
    )

    alerts = result.data["recent_alerts"]
    assert [item["pipeline"] for item in alerts] == ["p5", "p4", "p3", "p2", "p1"]
    assert [item["ts"] for item in alerts] == [1005, 1004, 1003, 1002, 1001]


async def test_situation_does_not_turn_failed_stats_into_zero() -> None:
    routes = situation_routes([], health={"status": "healthy", "mode": "sync"})
    routes[HISTORY_STATS_PATH] = httpx.Response(
        503, json={"error": {"code": "unavailable", "message": "history down"}}
    )

    result = await tool("get_situation").handler(
        {}, make_ctx(route_handler(routes))
    )

    assert result.data["alerts_today"] is None
    assert result.data["warnings"]
    assert any(
        item["source"] == HISTORY_STATS_PATH for item in result.data["warnings"]
    )


# ---------------------------------------------------------------------------
# get_system_health
# ---------------------------------------------------------------------------


async def test_system_health_combines_health_and_system_metrics() -> None:
    seen: list[dict] = []
    routes = {
        HEALTH_PATH: {
            "status": "healthy",
            "mode": "async",
            "timestamp": 1796600000,
            "checks": {"mediamtx_hls": True, "mediamtx_rtmp": False},
        },
        METRICS_PATH: {
            "system": {
                "cpu_percent": 12.5,
                "gpu_util_percent": 40.0,
                "gpu_memory_mb": 1024,
                "gpu_memory_total_mb": 8192,
                "active_pipelines": 3,
                "device_model": "JP72",
                "uptime_s": 99,
            },
            "resources": {"warnings": ["ram"], "ram": {"current": 92, "peak": 97, "avg": 88,
                          "samples": 20, "limit": 90, "private": "ignored"}, "gpu": {"samples": 0}},
            "encoder": {"hw_used": 1, "hw_limit": 12, "fallback_pipelines": ["p2"]},
        },
    }

    result = await tool("get_system_health").handler(
        {}, make_ctx(route_handler(routes, seen))
    )

    assert result.data["status"] == "healthy"
    assert result.data["mode"] == "async"
    assert result.data["hls"] is True
    assert result.data["rtmp"] is False
    assert result.data["system"]["cpu_percent"] == 12.5
    assert result.data["system"]["gpu_util_percent"] == 40.0
    assert result.data["system"]["active_pipelines"] == 3
    assert result.data["system"]["device_model"] == "JP72"
    assert result.data["resources_5min"] == [
        {"resource": "内存", "warning": True, "current": 92, "peak": 97, "avg": 88,
         "samples": 20, "limit": 90}
    ]
    assert result.data["encoder"]["hw_used"] == 1
    assert result.card is not None
    assert result.card["type"] == "health"
    assert result.card["title"] == "系统健康"
    assert {item["path"] for item in seen} == {HEALTH_PATH, METRICS_PATH}


async def test_system_health_degrades_when_metrics_fail() -> None:
    routes = {
        HEALTH_PATH: {
            "status": "healthy",
            "mode": "sync",
            "checks": {"mediamtx_hls": True, "mediamtx_rtmp": True},
        },
        METRICS_PATH: httpx.Response(
            503, json={"error": {"code": "unavailable", "message": "metrics down"}}
        ),
    }

    result = await tool("get_system_health").handler(
        {}, make_ctx(route_handler(routes))
    )

    assert result.data["status"] == "healthy"
    assert result.data["system"] == {}
    assert result.data["warnings"]
    assert result.card is not None


async def test_system_health_propagates_a_failed_health_check() -> None:
    routes = {
        HEALTH_PATH: httpx.Response(
            503, json={"error": {"code": "unavailable", "message": "health down"}}
        ),
        METRICS_PATH: {"system": {}},
    }

    with pytest.raises(BackendError):
        await tool("get_system_health").handler(
            {}, make_ctx(route_handler(routes))
        )


# ---------------------------------------------------------------------------
# Cards and specs
# ---------------------------------------------------------------------------


def test_card_helper_only_adds_actions_when_supplied() -> None:
    assert card("health", "系统健康", {"ok": True}) == {
        "type": "health",
        "title": "系统健康",
        "data": {"ok": True},
    }
    actions = [{"label": "实施台", "href": "#/impl"}]
    built = card("health", "系统健康", {"ok": True}, actions)
    assert built["actions"] == actions
    assert built["actions"] is not actions


def test_role_actions_only_give_dev_the_editor() -> None:
    impl = role_actions("impl", "p1")
    assert [item["label"] for item in impl] == ["实施台", "大屏", "告警"]
    assert all(item["label"] != "在编辑器打开" for item in impl)

    dev = role_actions("dev", "p 1")
    assert dev[0] == {"label": "在编辑器打开", "href": "#/editor?id=p%201"}
    assert [item["label"] for item in dev[1:]] == ["实施台", "大屏", "告警"]

    assert role_actions("dev")[0]["href"] == "#/editor"


async def test_situation_card_actions_are_role_scoped() -> None:
    routes = situation_routes([{"id": "p1", "running": True}])

    dev = await tool("get_situation").handler(
        {}, make_ctx(route_handler(routes), role="dev")
    )
    impl = await tool("get_situation").handler(
        {}, make_ctx(route_handler(routes), role="impl")
    )

    dev_labels = [item["label"] for item in dev.card["actions"]]
    impl_labels = [item["label"] for item in impl.card["actions"]]
    assert "在编辑器打开" in dev_labels
    assert "在编辑器打开" not in impl_labels
    assert {"实施台", "大屏", "告警"} <= set(impl_labels)


def test_system_tools_export_expected_specs() -> None:
    names = {spec.name for spec in system_tools.TOOLS}
    assert names == {"get_situation", "get_system_health"}
    for spec in system_tools.TOOLS:
        assert spec.read_only is True
        assert spec.roles == frozenset({"dev", "impl"})
        assert spec.parameters["type"] == "object"
        assert spec.parameters["properties"] == {}
        assert callable(spec.handler)
