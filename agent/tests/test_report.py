"""Tests for alert-report aggregation and the ``build_alert_report`` tool.

All backend calls use ``httpx.MockTransport``; no real backend, model, or LLM
is contacted. The report totals must come only from
``/api/v1/alerts/history/stats`` -- the 500-record in-memory list and legacy
``/alerts/stats`` endpoint must never be used as a fallback.
"""

from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest

from agent.auth import hash_token
from agent.backend import BackendClient
from agent.config import AgentConfig
from agent.reporting import ReportRequest, build_report
from agent.sessions import Session
from agent.tools import report as report_tools
from agent.tools.base import ToolContext, ToolResult

TOKEN = "tok-user-SECRET-0123456789"
BASE_URL = "http://backend.test:8080"
TZ = "Asia/Shanghai"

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
    return next(spec for spec in report_tools.TOOLS if spec.name == name)


def stats_payload(**overrides) -> dict:
    payload = {
        "total": 5,
        "by_status": {"new": 2, "ack": 2, "dismiss": 1, "resolve": 0},
        "by_type": {"person_intrusion": 3, "fall": 2},
        "by_pipeline": {"p1": 5},
        "by_day": [{"date": "2026-12-08", "total": 5}],
        "from_ms": 1000,
        "to_ms": 2000,
        "truncated": False,
    }
    payload.update(overrides)
    return payload


def evidence_payload(files: list[dict], **overrides) -> dict:
    payload = {
        "pipeline": "p1",
        "total": len(files),
        "has_more": False,
        "retention_hours": 24,
        "files": files,
    }
    payload.update(overrides)
    return payload


def evidence_file(name: str, mtime_ms: int, kind: str = "image") -> dict:
    return {
        "dir_index": 0,
        "name": name,
        "kind": kind,
        "size": 10,
        "mtime_ms": mtime_ms,
    }


async def test_report_card_uses_history_stats_and_bounded_evidence() -> None:
    seen: list[dict] = []
    now = int(time.time() * 1000)
    routes = {
        HISTORY_STATS_PATH: stats_payload(),
        EVIDENCE_PATH: evidence_payload(
            [
                evidence_file("new.jpg", now - 1000),
                evidence_file("clip.mp4", now - 2000, "video"),
            ]
        ),
    }

    result = await tool("build_alert_report").handler(
        {
            "from": now - 6 * 3600 * 1000,
            "to": now,
            "pipeline_id": "p1",
            "group_by": "type",
        },
        make_ctx(route_handler(routes, seen)),
    )

    assert isinstance(result, ToolResult)
    assert "error" not in result.data
    assert [item["path"] for item in seen] == [
        HISTORY_STATS_PATH,
        EVIDENCE_PATH,
    ]
    assert "/api/v1/alerts" not in [item["path"] for item in seen]
    assert "/api/v1/alerts/stats" not in [item["path"] for item in seen]
    assert "/alerts/stats" not in [item["path"] for item in seen]

    stats_call = seen[0]
    assert stats_call["params"]["pipeline"] == "p1"
    assert int(stats_call["params"]["from"]) == now - 6 * 3600 * 1000
    assert int(stats_call["params"]["to"]) == now

    evidence_call = seen[1]
    assert evidence_call["params"]["pipeline"] == "p1"
    assert int(evidence_call["params"]["from"]) == now - 6 * 3600 * 1000
    assert int(evidence_call["params"]["to"]) == now
    assert int(evidence_call["params"]["limit"]) == 20

    data = result.data
    assert data["kind"] == "report"
    assert data["total"] == 5
    assert data["by_status"] == {
        "new": 2,
        "ack": 2,
        "dismiss": 1,
        "resolve": 0,
    }
    assert data["by_type"] == {"person_intrusion": 3, "fall": 2}
    assert data["by_pipeline"] == {"p1": 5}
    assert data["by_day"] == [{"date": "2026-12-08", "total": 5}]
    assert data["truncated"] is False
    assert data["pipeline_id"] == "p1"
    assert data["group_by"] == "type"
    assert data["from_ms"] == now - 6 * 3600 * 1000
    assert data["to_ms"] == now
    assert data["as_of_ms"] > 0
    assert datetime.fromisoformat(data["as_of"]).tzinfo is not None
    assert data["evidence_expired"] is False
    assert [
        (item["name"], item["pipeline"], item["dir"])
        for item in data["top_evidence"]
    ] == [("new.jpg", "p1", 0), ("clip.mp4", "p1", 0)]
    for item in data["top_evidence"]:
        assert set(item) == {"pipeline", "dir", "name"}
    assert data["evidence"]["expired_count"] == 0
    assert data["evidence"]["missing"] is False

    assert result.card is not None
    assert result.card["type"] == "report"
    assert result.card["data"] == result.data


async def test_report_above_500_uses_the_endpoint_total_and_truncated_flag() -> None:
    seen: list[dict] = []
    routes = {
        HISTORY_STATS_PATH: stats_payload(
            total=1234,
            by_status={"new": 1000, "ack": 200, "dismiss": 20, "resolve": 14},
            by_type={"person_intrusion": 1234},
            by_pipeline={"p1": 900, "p2": 334},
            by_day=[{"date": "2026-12-08", "total": 1234}],
            truncated=True,
        )
    }

    result = await tool("build_alert_report").handler(
        {"from": 1000, "to": 2000}, make_ctx(route_handler(routes, seen))
    )

    assert [item["path"] for item in seen] == [HISTORY_STATS_PATH]
    assert result.data["total"] == 1234
    assert result.data["truncated"] is True
    assert result.data["top_evidence"] == []
    assert result.data["evidence_expired"] is False


async def test_report_marks_evidence_expired_from_files_and_from_the_range() -> None:
    seen: list[dict] = []
    now = int(time.time() * 1000)
    from_ms = now - 7 * 86400 * 1000
    routes = {
        HISTORY_STATS_PATH: stats_payload(total=2),
        EVIDENCE_PATH: evidence_payload(
            [
                evidence_file("old-1.jpg", now - 3 * 86400 * 1000),
                evidence_file("old-2.jpg", now - 4 * 86400 * 1000),
            ]
        ),
    }
    handler = tool("build_alert_report").handler

    # All matching files are past the 24h retention window: the evidence tool
    # reports expired=True/expired_count>0 while missing stays False.
    result = await handler(
        {"from": from_ms, "to": now, "pipeline_id": "p1"},
        make_ctx(route_handler(routes, seen)),
    )
    assert result.data["top_evidence"] == []
    assert result.data["evidence"]["expired"] is True
    assert result.data["evidence"]["expired_count"] == 2
    assert result.data["evidence"]["missing"] is False
    assert result.data["evidence_expired"] is True

    # A report range older than retention also makes evidence expired even
    # when the newest returned file is still retained.
    routes[EVIDENCE_PATH] = evidence_payload(
        [evidence_file("new.jpg", now - 1000)]
    )
    result = await handler(
        {"from": from_ms, "to": now, "pipeline_id": "p1"},
        make_ctx(route_handler(routes, seen)),
    )
    assert result.data["evidence"]["expired"] is False
    assert [item["name"] for item in result.data["top_evidence"]] == ["new.jpg"]
    assert result.data["evidence_expired"] is True


async def test_report_empty_range_returns_zeros_not_missing_evidence() -> None:
    now = int(time.time() * 1000)
    routes = {
        HISTORY_STATS_PATH: {
            "total": 0,
            "by_status": {"new": 0, "ack": 0, "dismiss": 0, "resolve": 0},
            "by_type": {},
            "by_pipeline": {},
            "by_day": [],
            "truncated": False,
        },
        EVIDENCE_PATH: evidence_payload([], retention_hours=0),
    }

    result = await tool("build_alert_report").handler(
        {"from": now - 3600 * 1000, "to": now, "pipeline_id": "p1"},
        make_ctx(route_handler(routes)),
    )

    assert result.data["total"] == 0
    assert result.data["by_status"] == {
        "new": 0,
        "ack": 0,
        "dismiss": 0,
        "resolve": 0,
    }
    assert result.data["by_type"] == {}
    assert result.data["by_pipeline"] == {}
    assert result.data["by_day"] == []
    assert result.data["top_evidence"] == []
    assert result.data["evidence"]["missing"] is True
    assert result.data["evidence_expired"] is False
    assert result.data["truncated"] is False
    assert result.data["as_of"]


async def test_report_defaults_to_today_in_agent_tz() -> None:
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

    result = await tool("build_alert_report").handler(
        {}, make_ctx(route_handler(routes, seen))
    )

    assert [item["path"] for item in seen] == [HISTORY_STATS_PATH]
    params = seen[0]["params"]
    local_start = datetime.fromtimestamp(
        int(params["from"]) / 1000, ZoneInfo(TZ)
    )
    assert (
        local_start.hour,
        local_start.minute,
        local_start.second,
        local_start.microsecond,
    ) == (0, 0, 0, 0)
    assert int(params["from"]) <= int(params["to"])
    assert result.data["from_ms"] == int(params["from"])
    assert result.data["to_ms"] == int(params["to"])
    assert result.data["group_by"] == "type"
    assert result.data["tz"] == TZ


async def test_report_rejects_invalid_arguments_without_requests() -> None:
    seen: list[dict] = []
    routes = {
        HISTORY_STATS_PATH: stats_payload(),
        EVIDENCE_PATH: evidence_payload([]),
    }
    handler = tool("build_alert_report").handler

    for args in (
        {"from": 2000, "to": 1000},
        {"from": "not-a-number"},
        {"to": -5},
        {"group_by": "bogus"},
    ):
        result = await handler(args, make_ctx(route_handler(routes, seen)))
        assert isinstance(result, ToolResult)
        assert "error" in result.data
        assert result.card is None

    assert seen == []


async def test_report_clamps_ranges_longer_than_31_days() -> None:
    seen: list[dict] = []
    routes = {HISTORY_STATS_PATH: stats_payload()}
    start = 1_700_000_000_000
    end = start + 40 * 86400 * 1000

    result = await tool("build_alert_report").handler(
        {"from": start, "to": end}, make_ctx(route_handler(routes, seen))
    )

    params = seen[0]["params"]
    assert int(params["to"]) == end
    assert int(params["to"]) - int(params["from"]) == 31 * 86400 * 1000
    assert result.data["from_ms"] == end - 31 * 86400 * 1000
    assert result.data["warnings"]


async def test_build_report_direct_interface_and_validation() -> None:
    seen: list[dict] = []
    now = int(time.time() * 1000)
    routes = {
        HISTORY_STATS_PATH: stats_payload(),
        EVIDENCE_PATH: evidence_payload(
            [evidence_file("new.jpg", now - 1000)]
        ),
    }
    backend = BackendClient(
        BASE_URL, transport=httpx.MockTransport(route_handler(routes, seen))
    )
    request = ReportRequest(
        from_ms=now - 3600 * 1000,
        to_ms=now,
        pipeline_id="p1",
        group_by="day",
    )

    data = await build_report(
        backend, TOKEN, "dev", request, tz=TZ, now_ms=now
    )

    assert data["total"] == 5
    assert data["group_by"] == "day"
    assert data["as_of_ms"] == now
    assert data["as_of"].endswith("+08:00")
    assert [item["name"] for item in data["top_evidence"]] == ["new.jpg"]

    with pytest.raises(ValueError):
        await build_report(
            backend,
            TOKEN,
            "dev",
            ReportRequest(
                from_ms=now, to_ms=now - 1, pipeline_id=None, group_by="type"
            ),
            tz=TZ,
            now_ms=now,
        )


async def test_report_degrades_when_evidence_is_unavailable() -> None:
    seen: list[dict] = []
    now = int(time.time() * 1000)
    routes = {
        HISTORY_STATS_PATH: stats_payload(total=2),
        EVIDENCE_PATH: httpx.Response(500, json={"error": "evidence down"}),
    }

    result = await tool("build_alert_report").handler(
        {"from": now - 3600 * 1000, "to": now, "pipeline_id": "p1"},
        make_ctx(route_handler(routes, seen)),
    )

    assert result.data["total"] == 2
    assert result.data["top_evidence"] == []
    assert result.data["evidence_expired"] is False
    assert any(
        warning["source"] == EVIDENCE_PATH
        for warning in result.data["warnings"]
    )
    assert result.card is not None


async def test_report_card_actions_are_role_scoped() -> None:
    now = int(time.time() * 1000)
    routes = {
        HISTORY_STATS_PATH: stats_payload(),
        EVIDENCE_PATH: evidence_payload([]),
    }

    dev = await tool("build_alert_report").handler(
        {"from": now - 3600 * 1000, "to": now, "pipeline_id": "p1"},
        make_ctx(route_handler(routes), "dev"),
    )
    impl = await tool("build_alert_report").handler(
        {"from": now - 3600 * 1000, "to": now, "pipeline_id": "p1"},
        make_ctx(route_handler(routes), "impl"),
    )

    assert "在编辑器打开" in [action["label"] for action in dev.card["actions"]]
    assert "在编辑器打开" not in [
        action["label"] for action in impl.card["actions"]
    ]


def test_report_tool_exports_expected_spec() -> None:
    assert {spec.name for spec in report_tools.TOOLS} == {"build_alert_report"}
    spec = tool("build_alert_report")
    assert spec.read_only is True
    assert spec.roles == frozenset({"dev", "impl"})
    assert spec.parameters["type"] == "object"
    assert set(spec.parameters["properties"]) == {
        "from",
        "to",
        "pipeline_id",
        "group_by",
    }
    assert callable(spec.handler)
