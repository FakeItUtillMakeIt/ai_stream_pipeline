"""Tests for the backend log tool and its redaction/role rules.

All backend calls are served by ``httpx.MockTransport``; no real server, model,
or LLM is contacted.
"""

from __future__ import annotations

import json

import httpx

from agent.auth import hash_token
from agent.backend import BackendClient
from agent.config import AgentConfig
from agent.sessions import Session
from agent.tools import logs as log_tools
from agent.tools.base import ToolContext, ToolResult

TOKEN = "tok-user-SECRET-0123456789"
BASE_URL = "http://backend.test:8080"
LOGS_PATH = "/api/v1/logs"


def make_config() -> AgentConfig:
    return AgentConfig(
        backend_url=BASE_URL,
        llm_base_url="",
        llm_api_key="",
        llm_model="",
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
    return next(spec for spec in log_tools.TOOLS if spec.name == name)


def logs_payload(lines: list[dict], *, matched: int | None = None) -> dict:
    return {
        "file": "app-2026-12-08.log",
        "dir": "/opt/ai_stream/logs",
        "pipeline": "p1",
        "levels": "info,warn,error",
        "since": "",
        "matched": len(lines) if matched is None else matched,
        "lines": lines,
    }


# ---------------------------------------------------------------------------
# Role rules
# ---------------------------------------------------------------------------


async def test_impl_without_a_pipeline_is_rejected_before_any_request() -> None:
    seen: list[dict] = []
    handler = tool("get_logs").handler
    routes = {LOGS_PATH: logs_payload([])}

    for args in ({}, {"pipeline_id": ""}, {"pipeline_id": "   "}, {"pipeline_id": 5}):
        result = await handler(args, make_ctx(route_handler(routes, seen), "impl"))
        assert isinstance(result, ToolResult)
        assert "error" in result.data
        assert result.card is None

    assert seen == []


async def test_dev_can_query_globally_without_a_pipeline() -> None:
    seen: list[dict] = []
    routes = {
        LOGS_PATH: logs_payload(
            [
                {
                    "ts": "2026-12-08 10:00:00.000",
                    "level": "info",
                    "src": "api",
                    "pipeline": "",
                    "node": "",
                    "msg": "server started",
                }
            ]
        )
    }

    result = await tool("get_logs").handler(
        {}, make_ctx(route_handler(routes, seen), "dev")
    )

    assert len(seen) == 1
    params = seen[0]["params"]
    assert "pipeline" not in params
    assert result.data["pipeline"] == ""
    assert result.data["lines"][0]["msg"] == "server started"
    assert "dir" not in result.data
    assert result.card is not None
    assert result.card["type"] == "logs"
    assert result.card["data"] == result.data


async def test_impl_with_pipeline_passes_filters_and_caps_limit() -> None:
    seen: list[dict] = []
    routes = {LOGS_PATH: logs_payload([], matched=0)}

    result = await tool("get_logs").handler(
        {
            "pipeline_id": "p1",
            "level": "warn",
            "since": "2026-12-08 09:00:00",
            "limit": 9999,
        },
        make_ctx(route_handler(routes, seen), "impl"),
    )

    params = seen[0]["params"]
    assert params["pipeline"] == "p1"
    assert params["levels"] == "warn"
    assert params["since"] == "2026-12-08 09:00:00"
    assert int(params["limit"]) == 200
    assert result.data["limit"] == 200
    assert result.data["pipeline"] == "p1"
    assert result.card is not None


# ---------------------------------------------------------------------------
# Redaction and filtering
# ---------------------------------------------------------------------------


async def test_logs_redact_tokens_rtsp_passwords_and_api_keys() -> None:
    routes = {
        LOGS_PATH: logs_payload(
            [
                {
                    "ts": "2026-12-08 10:00:00.000",
                    "level": "error",
                    "src": "rtsp_source",
                    "pipeline": "p1",
                    "node": "src1",
                    "msg": (
                        "connect rtsp://admin:cam-pass@10.0.0.5:554/live failed "
                        "token=query-secret sk-abc"
                    ),
                },
                {
                    "ts": "2026-12-08 10:00:01.000",
                    "level": "info",
                    "src": "api",
                    "pipeline": "p1",
                    "node": "",
                    "msg": "Authorization: Bearer abc.def.ghi password=hunter2",
                },
            ]
        )
    }

    result = await tool("get_logs").handler(
        {"pipeline_id": "p1"}, make_ctx(route_handler(routes))
    )

    text = json.dumps(result.data, ensure_ascii=False)
    for secret in (
        "cam-pass",
        "query-secret",
        "sk-abc",
        "abc.def.ghi",
        "hunter2",
    ):
        assert secret not in text
    assert "rtsp://***@10.0.0.5:554/live" in text
    assert "Bearer [redacted]" in text
    assert len(result.data["lines"]) == 2


async def test_logs_q_filters_lines_after_backend_fetch() -> None:
    routes = {
        LOGS_PATH: logs_payload(
            [
                {
                    "ts": "1",
                    "level": "info",
                    "src": "api",
                    "pipeline": "p1",
                    "node": "n1",
                    "msg": "all good",
                },
                {
                    "ts": "2",
                    "level": "error",
                    "src": "infer",
                    "pipeline": "p1",
                    "node": "n2",
                    "msg": "CUDA timeout while loading",
                },
            ]
        )
    }

    result = await tool("get_logs").handler(
        {"pipeline_id": "p1", "q": "timeout"}, make_ctx(route_handler(routes))
    )

    assert [line["msg"] for line in result.data["lines"]] == [
        "CUDA timeout while loading"
    ]
    assert result.data["returned"] == 1
    assert result.data["matched"] == 2
    assert result.data["truncated"] is True


async def test_logs_handle_a_malformed_payload_and_report_truncation() -> None:
    routes = {LOGS_PATH: {"file": "app.log", "matched": 5, "lines": "bad"}}

    result = await tool("get_logs").handler(
        {"pipeline_id": "p1"}, make_ctx(route_handler(routes))
    )

    assert result.data["lines"] == []
    assert result.data["warnings"]
    assert result.card is not None

    routes[LOGS_PATH] = logs_payload(
        [
            {
                "ts": "1",
                "level": "info",
                "src": "api",
                "pipeline": "p1",
                "node": "",
                "msg": "one",
            }
        ],
        matched=8,
    )
    result = await tool("get_logs").handler(
        {"pipeline_id": "p1"}, make_ctx(route_handler(routes))
    )
    assert result.data["truncated"] is True
    assert result.data["matched"] == 8


async def test_log_cards_are_role_scoped() -> None:
    routes = {LOGS_PATH: logs_payload([])}

    dev = await tool("get_logs").handler(
        {"pipeline_id": "p1"}, make_ctx(route_handler(routes), "dev")
    )
    impl = await tool("get_logs").handler(
        {"pipeline_id": "p1"}, make_ctx(route_handler(routes), "impl")
    )

    assert "在编辑器打开" in [action["label"] for action in dev.card["actions"]]
    assert "在编辑器打开" not in [
        action["label"] for action in impl.card["actions"]
    ]


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------


def test_log_tools_export_expected_spec() -> None:
    assert {spec.name for spec in log_tools.TOOLS} == {"get_logs"}
    spec = tool("get_logs")
    assert spec.read_only is True
    assert spec.roles == frozenset({"dev", "impl"})
    assert spec.parameters["type"] == "object"
    assert spec.parameters["properties"]["limit"]["maximum"] == 200
    assert "pipeline_id" in spec.parameters["properties"]
    assert callable(spec.handler)
