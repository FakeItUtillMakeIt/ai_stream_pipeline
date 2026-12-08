"""Tests for the alert query/stats and evidence tools.

All backend calls are served by ``httpx.MockTransport``; no real server, model,
or LLM is contacted.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx

from agent.auth import hash_token
from agent.backend import BackendClient
from agent.config import AgentConfig
from agent.sessions import Session
from agent.tools import alerts as alert_tools
from agent.tools import evidence as evidence_tools
from agent.tools.base import ToolContext, ToolResult

TOKEN = "tok-user-SECRET-0123456789"
BASE_URL = "http://backend.test:8080"
TZ = "Asia/Shanghai"

ALERTS_PATH = "/api/v1/alerts"
HISTORY_STATS_PATH = "/api/v1/alerts/history/stats"
EVIDENCE_PATH = "/api/v1/evidence/list"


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
    for module in (alert_tools, evidence_tools):
        for spec in module.TOOLS:
            if spec.name == name:
                return spec
    raise AssertionError(f"unknown tool {name}")


# ---------------------------------------------------------------------------
# query_alerts
# ---------------------------------------------------------------------------


async def test_query_alerts_maps_filters_and_caps_limit() -> None:
    seen: list[dict] = []
    routes = {
        ALERTS_PATH: {
            "total": 1,
            "items": [
                {
                    "uid": "p1#a1",
                    "pipeline": "p1",
                    "ts": 123,
                    "type": "person_intrusion",
                    "level": "warn",
                    "description": "有人闯入",
                    "proc": "ack",
                }
            ],
        }
    }

    result = await tool("query_alerts").handler(
        {
            "pipeline_id": "p1",
            "alert_type": "person_intrusion",
            "status": "ack",
            "from": 1000,
            "to": 2000,
            "limit": 500,
        },
        make_ctx(route_handler(routes, seen)),
    )

    assert len(seen) == 1
    call = seen[0]
    assert call["path"] == ALERTS_PATH
    assert call["params"]["pipeline"] == "p1"
    assert call["params"]["type"] == "person_intrusion"
    assert call["params"]["proc"] == "ack"
    assert int(call["params"]["from"]) == 1000
    assert int(call["params"]["to"]) == 2000
    assert int(call["params"]["limit"]) == 100
    assert result.data["limit"] == 100
    assert result.data["total"] == 1
    assert result.data["items"][0]["uid"] == "p1#a1"
    assert result.card is not None
    assert result.card["type"] == "alerts"
    assert result.card["data"] == result.data


async def test_query_alerts_defaults_to_today_and_uses_memory_endpoint() -> None:
    seen: list[dict] = []
    routes = {ALERTS_PATH: {"total": 0, "items": []}}

    result = await tool("query_alerts").handler(
        {}, make_ctx(route_handler(routes, seen))
    )

    assert [item["path"] for item in seen] == [ALERTS_PATH]
    params = seen[0]["params"]
    from_ms = int(params["from"])
    to_ms = int(params["to"])
    assert 0 < from_ms <= to_ms
    local_start = datetime.fromtimestamp(from_ms / 1000, ZoneInfo(TZ))
    assert (
        local_start.hour,
        local_start.minute,
        local_start.second,
        local_start.microsecond,
    ) == (0, 0, 0, 0)
    assert result.data["limit"] == 20
    assert result.data["items"] == []
    assert "500" in result.data["caveat"]


async def test_query_alerts_redacts_text_and_drops_raw_alert_payload() -> None:
    routes = {
        ALERTS_PATH: {
            "total": 1,
            "items": [
                {
                    "uid": "p1#a1",
                    "pipeline": "p1",
                    "ts": 123,
                    "type": "person_intrusion",
                    "level": "warn",
                    "description": (
                        "检测到 rtsp://admin:cam-pass@10.0.0.5/live "
                        "token=query-secret sk-abc"
                    ),
                    "post_gate": {
                        "decision": "PUSH",
                        "confidence": 0.92,
                        "reason": "达标",
                    },
                    "snapshot": "/state/secret-snapshot.jpg",
                    "api_key": "sk-raw-secret",
                    "alert": {"description": "Bearer abc.def"},
                }
            ],
        }
    }

    result = await tool("query_alerts").handler(
        {}, make_ctx(route_handler(routes))
    )

    item = result.data["items"][0]
    assert item["decision"] == "PUSH"
    assert item["confidence"] == 0.92
    assert item["has_evidence"] is True
    assert "api_key" not in item
    assert "snapshot" not in item
    text = json.dumps(result.data, ensure_ascii=False)
    for secret in (
        "cam-pass",
        "query-secret",
        "sk-abc",
        "sk-raw-secret",
        "abc.def",
        "/state/secret-snapshot.jpg",
    ):
        assert secret not in text


async def test_query_alerts_rejects_an_invalid_range_without_a_request() -> None:
    seen: list[dict] = []
    routes = {ALERTS_PATH: {"total": 0, "items": []}}
    handler = tool("query_alerts").handler

    for args in (
        {"from": 2000, "to": 1000},
        {"from": "not-a-number"},
        {"to": -5},
    ):
        result = await handler(args, make_ctx(route_handler(routes, seen)))
        assert isinstance(result, ToolResult)
        assert "error" in result.data
        assert result.card is None

    assert seen == []


# ---------------------------------------------------------------------------
# get_alert_stats
# ---------------------------------------------------------------------------


async def test_alert_stats_uses_history_stats_and_propagates_truncated() -> None:
    seen: list[dict] = []
    routes = {
        HISTORY_STATS_PATH: {
            "total": 5,
            "by_status": {"new": 2, "ack": 2, "dismiss": 1, "resolve": 0},
            "by_type": {"person_intrusion": 5},
            "by_pipeline": {"p1": 5},
            "by_day": [{"date": "2026-12-08", "total": 5}],
            "from_ms": 1000,
            "to_ms": 2000,
            "truncated": True,
        }
    }

    result = await tool("get_alert_stats").handler(
        {"pipeline_id": "p1", "from": 1000, "to": 2000},
        make_ctx(route_handler(routes, seen)),
    )

    assert [item["path"] for item in seen] == [HISTORY_STATS_PATH]
    assert "/api/v1/alerts/stats" not in [item["path"] for item in seen]
    params = seen[0]["params"]
    assert params["pipeline"] == "p1"
    assert int(params["from"]) == 1000
    assert int(params["to"]) == 2000
    assert result.data["total"] == 5
    assert result.data["by_status"] == {
        "new": 2,
        "ack": 2,
        "dismiss": 1,
        "resolve": 0,
    }
    assert result.data["by_type"] == {"person_intrusion": 5}
    assert result.data["by_pipeline"] == {"p1": 5}
    assert result.data["by_day"] == [{"date": "2026-12-08", "total": 5}]
    assert result.data["truncated"] is True
    assert result.card is not None
    assert result.card["type"] == "alert_stats"
    assert result.card["data"] == result.data


async def test_alert_stats_defaults_to_today_and_clamps_long_ranges() -> None:
    seen: list[dict] = []
    routes = {
        HISTORY_STATS_PATH: {
            "total": 0,
            "by_status": {},
            "by_type": {},
            "by_pipeline": {},
            "by_day": [],
            "truncated": False,
        }
    }

    await tool("get_alert_stats").handler(
        {}, make_ctx(route_handler(routes, seen))
    )
    default_params = seen[0]["params"]
    local_start = datetime.fromtimestamp(
        int(default_params["from"]) / 1000, ZoneInfo(TZ)
    )
    assert (local_start.hour, local_start.minute, local_start.second) == (0, 0, 0)

    start = 1_700_000_000_000
    end = start + 40 * 86400 * 1000
    result = await tool("get_alert_stats").handler(
        {"from": start, "to": end},
        make_ctx(route_handler(routes, seen)),
    )
    clamped = seen[1]["params"]
    assert int(clamped["to"]) == end
    assert int(clamped["to"]) - int(clamped["from"]) == 31 * 86400 * 1000
    assert result.data["warnings"]


# ---------------------------------------------------------------------------
# list_evidence
# ---------------------------------------------------------------------------


async def test_list_evidence_returns_only_retained_links_and_marks_expired() -> None:
    seen: list[dict] = []
    now = int(time.time() * 1000)
    routes = {
        EVIDENCE_PATH: {
            "pipeline": "p1",
            "play_url": "http://host/live/p1.m3u8?token=PLAY-SECRET",
            "total": 3,
            "has_more": False,
            "retention_hours": 24,
            "files": [
                {
                    "dir_index": 0,
                    "name": "new.jpg",
                    "kind": "image",
                    "category": "snapshot",
                    "size": 10,
                    "mtime_ms": now - 1000,
                },
                {
                    "dir_index": 1,
                    "name": "old.mp4",
                    "kind": "video",
                    "category": "video",
                    "size": 20,
                    "mtime_ms": now - 25 * 3600 * 1000,
                },
                {
                    "dir_index": 0,
                    "name": "new2.mp4",
                    "kind": "video",
                    "category": "video",
                    "size": 30,
                    "mtime_ms": now - 2000,
                },
            ],
        }
    }

    result = await tool("list_evidence").handler(
        {"pipeline_id": "p1", "kind": "all", "limit": 500},
        make_ctx(route_handler(routes, seen)),
    )

    assert len(seen) == 1
    params = seen[0]["params"]
    assert seen[0]["path"] == EVIDENCE_PATH
    assert params["pipeline"] == "p1"
    assert "kind" not in params
    assert int(params["limit"]) == 200
    assert result.data["returned"] == 3
    assert result.data["retained_count"] == 2
    assert result.data["expired_count"] == 1
    assert result.data["expired"] is True
    assert result.data["missing"] is False
    assert [item["name"] for item in result.data["files"]] == [
        "new.jpg",
        "new2.mp4",
    ]
    for item in result.data["files"]:
        assert set(item) == {"pipeline", "dir", "name"}
        assert item["pipeline"] == "p1"
        assert item["dir"] in {0, 1}
        assert item["name"]
    text = json.dumps(result.data, ensure_ascii=False)
    assert "PLAY-SECRET" not in text
    assert "play_url" not in text
    assert result.card is not None
    assert result.card["type"] == "evidence"
    assert result.card["data"] == result.data


async def test_list_evidence_marks_missing_and_keeps_all_when_retention_off() -> None:
    now = int(time.time() * 1000)
    routes = {
        EVIDENCE_PATH: {
            "pipeline": "p1",
            "total": 0,
            "has_more": False,
            "retention_hours": 24,
            "files": [],
        }
    }
    result = await tool("list_evidence").handler(
        {"pipeline_id": "p1"}, make_ctx(route_handler(routes))
    )
    assert result.data["files"] == []
    assert result.data["missing"] is True
    assert result.data["expired_count"] == 0

    routes[EVIDENCE_PATH] = {
        "pipeline": "p1",
        "total": 1,
        "has_more": False,
        "retention_hours": 0,
        "files": [
            {
                "dir_index": 0,
                "name": "ancient.mp4",
                "kind": "video",
                "size": 1,
                "mtime_ms": now - 90 * 86400 * 1000,
            }
        ],
    }
    result = await tool("list_evidence").handler(
        {"pipeline_id": "p1"}, make_ctx(route_handler(routes))
    )
    assert result.data["missing"] is False
    assert result.data["expired_count"] == 0
    assert [item["name"] for item in result.data["files"]] == ["ancient.mp4"]
    assert not [
        warning
        for warning in result.data["warnings"]
        if "retention_hours" in warning["error"]
    ]


async def test_list_evidence_marks_all_expired_without_calling_it_missing() -> None:
    now = int(time.time() * 1000)
    routes = {
        EVIDENCE_PATH: {
            "pipeline": "p1",
            "total": 2,
            "has_more": False,
            "retention_hours": 24,
            "files": [
                {
                    "dir_index": 0,
                    "name": "old-1.jpg",
                    "kind": "image",
                    "size": 10,
                    "mtime_ms": now - 3 * 86400 * 1000,
                },
                {
                    "dir_index": 1,
                    "name": "old-2.mp4",
                    "kind": "video",
                    "size": 20,
                    "mtime_ms": now - 2 * 86400 * 1000,
                },
            ],
        }
    }

    result = await tool("list_evidence").handler(
        {"pipeline_id": "p1"}, make_ctx(route_handler(routes))
    )

    assert result.data["files"] == []
    assert result.data["retained_count"] == 0
    assert result.data["returned"] == 2
    assert result.data["expired"] is True
    assert result.data["expired_count"] == 2
    assert result.data["missing"] is False
    assert "已过期" in result.data["notice"]


async def test_list_evidence_warns_when_retention_metadata_is_unusable() -> None:
    now = int(time.time() * 1000)
    file_entry = {
        "dir_index": 0,
        "name": "ancient.mp4",
        "kind": "video",
        "size": 1,
        "mtime_ms": now - 90 * 86400 * 1000,
    }

    for raw_retention in ("missing", "24", True, -1):
        payload = {
            "pipeline": "p1",
            "total": 1,
            "has_more": False,
            "files": [file_entry],
        }
        if raw_retention != "missing":
            payload["retention_hours"] = raw_retention
        routes = {EVIDENCE_PATH: payload}

        result = await tool("list_evidence").handler(
            {"pipeline_id": "p1"}, make_ctx(route_handler(routes))
        )

        # Retention is unknown/invalid, so expiry cannot be inferred; the old
        # file is kept and the caller is warned rather than silently trusting
        # "retention off".
        assert result.data["retention_hours"] == 0
        assert result.data["expired"] is False
        assert [item["name"] for item in result.data["files"]] == [
            "ancient.mp4"
        ]
        assert any(
            warning["source"] == EVIDENCE_PATH
            and "retention_hours" in warning["error"]
            for warning in result.data["warnings"]
        )


async def test_list_evidence_requires_a_pipeline_id() -> None:
    seen: list[dict] = []
    handler = tool("list_evidence").handler
    routes = {EVIDENCE_PATH: {"files": []}}

    for args in ({}, {"pipeline_id": ""}, {"pipeline_id": "   "}, {"pipeline_id": 5}):
        result = await handler(args, make_ctx(route_handler(routes, seen)))
        assert "error" in result.data
        assert result.card is None

    assert seen == []


# ---------------------------------------------------------------------------
# Cards and specs
# ---------------------------------------------------------------------------


async def test_alert_and_evidence_cards_are_role_scoped() -> None:
    routes = {
        ALERTS_PATH: {"total": 0, "items": []},
        EVIDENCE_PATH: {
            "pipeline": "p1",
            "total": 0,
            "files": [],
            "retention_hours": 0,
        },
    }
    dev_alert = await tool("query_alerts").handler(
        {}, make_ctx(route_handler(routes), role="dev")
    )
    impl_alert = await tool("query_alerts").handler(
        {}, make_ctx(route_handler(routes), role="impl")
    )
    dev_evidence = await tool("list_evidence").handler(
        {"pipeline_id": "p1"}, make_ctx(route_handler(routes), role="dev")
    )
    impl_evidence = await tool("list_evidence").handler(
        {"pipeline_id": "p1"}, make_ctx(route_handler(routes), role="impl")
    )

    assert "在编辑器打开" in [
        action["label"] for action in dev_alert.card["actions"]
    ]
    assert "在编辑器打开" not in [
        action["label"] for action in impl_alert.card["actions"]
    ]
    assert "在编辑器打开" in [
        action["label"] for action in dev_evidence.card["actions"]
    ]
    assert "在编辑器打开" not in [
        action["label"] for action in impl_evidence.card["actions"]
    ]


def test_alert_and_evidence_tools_export_expected_specs() -> None:
    alert_names = {spec.name for spec in alert_tools.TOOLS}
    evidence_names = {spec.name for spec in evidence_tools.TOOLS}
    assert alert_names == {"query_alerts", "get_alert_stats"}
    assert evidence_names == {"list_evidence"}

    for spec in [*alert_tools.TOOLS, *evidence_tools.TOOLS]:
        assert spec.read_only is True
        assert spec.roles == frozenset({"dev", "impl"})
        assert spec.parameters["type"] == "object"
        assert callable(spec.handler)

    assert tool("query_alerts").parameters["properties"]["limit"]["maximum"] == 100
    assert tool("list_evidence").parameters["required"] == ["pipeline_id"]
    assert tool("list_evidence").parameters["properties"]["pipeline_id"]["type"] == (
        "string"
    )
