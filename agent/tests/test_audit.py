"""Tests for the append-only JSONL audit logger.

The audit trail is deliberately narrow: metadata, bounded arg/result summaries,
and a token hash; never the raw bearer token or conversation text.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent import auth
from agent.actions import ActionStore
from agent.audit import TOOL_MAX, AuditLogger
from agent.backend import BackendError
from agent.config import AgentConfig
from agent.llm import AssistantTurn, ToolCall
from agent.main import create_app
from agent.sessions import SessionStore
from agent.tools import build_registry

TOKEN_DEV = "tok-dev-audit-SECRET-0123456789"
WHOAMI_PATH = "/api/v1/whoami"
STATUS_PATH = "/api/v1/pipeline/status"
STOP_PATH = "/api/v1/pipeline/stop"
LLM_SECRET = "sk-audit-SECRET-0123456789"
BACKEND_URL = "http://backend.test:8080"
REQUIRED_FIELDS = {
    "ts",
    "request_id",
    "session_id",
    "role",
    "tool",
    "args_summary",
    "status",
    "latency_ms",
    "action_id",
    "confirmed",
    "result_summary",
}


@pytest.fixture(autouse=True)
def clear_role_cache() -> None:
    auth._role_cache.clear()
    yield
    auth._role_cache.clear()


class FakeAuditClock:
    def __init__(self, now: float = 1_700_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeBackend:
    def __init__(self) -> None:
        self.pipelines = {"p1": True}
        self.writes: list[tuple[str, dict]] = []
        self.calls: list[dict[str, Any]] = []

    async def get_json(self, path, token, params=None, timeout_s=None):
        self.calls.append({"path": path})
        if path == WHOAMI_PATH:
            if token != TOKEN_DEV:
                raise BackendError(401, "unauthorized", "bad token")
            return {"role": "dev", "auth_enabled": True}
        raise AssertionError(f"unexpected GET: {path}")

    async def post_json(self, path, token, body, timeout_s=None):
        self.calls.append({"path": path, "body": copy.deepcopy(body)})
        if path == STATUS_PATH:
            return {"id": body["id"], "running": self.pipelines[body["id"]]}
        if path == STOP_PATH:
            self.writes.append((path, copy.deepcopy(body)))
            self.pipelines[body["id"]] = False
            return {"status": "ok"}
        raise AssertionError(f"unexpected POST: {path}")


class FakeLLM:
    def __init__(self, turns: list) -> None:
        self._turns = list(turns)

    async def probe_tools(self) -> bool:
        return True

    async def chat(self, messages, tools) -> AssistantTurn:
        turn = self._turns.pop(0)
        if isinstance(turn, BaseException):
            raise turn
        return turn


def make_config() -> AgentConfig:
    return AgentConfig(
        backend_url=BACKEND_URL,
        llm_base_url="http://llm.test/v1",
        llm_api_key=LLM_SECRET,
        llm_model="tool-model",
    )


def action_turn(name: str, arguments: dict) -> AssistantTurn:
    return AssistantTurn(
        content=None,
        tool_calls=[
            ToolCall(
                id=f"call_{name}",
                name=name,
                arguments=json.dumps(arguments),
            )
        ],
    )


def read_audit_lines(directory: Path) -> list[dict]:
    lines: list[dict] = []
    for path in sorted(directory.glob("audit-*.jsonl")):
        for raw in path.read_text(encoding="utf-8").splitlines():
            if raw.strip():
                lines.append(json.loads(raw))
    return lines


def test_audit_writes_daily_jsonl_with_required_fields(tmp_path: Path) -> None:
    logger = AuditLogger(
        str(tmp_path / "agent_state"),
        tz="Asia/Shanghai",
        clock=FakeAuditClock(1_700_000_000.0),
    )

    line = logger.log(
        request_id="req_1",
        session_id="s_1",
        role="dev",
        token_hash="a" * 64,
        tool="list_pipelines",
        args_summary='{"pipeline_id": "p1"}',
        status="ok",
        latency_ms=42,
        action_id=None,
        confirmed=None,
        result_summary="keys: pipelines",
    )

    path = tmp_path / "agent_state" / "audit-20231115.jsonl"
    assert path.exists()
    stored = json.loads(path.read_text(encoding="utf-8").strip())
    assert line == stored
    assert REQUIRED_FIELDS <= set(stored)
    assert stored["ts"].startswith("2023-11-15T")
    assert stored["request_id"] == "req_1"
    assert stored["session_id"] == "s_1"
    assert stored["role"] == "dev"
    assert stored["token_hash"] == "a" * 64
    assert stored["tool"] == "list_pipelines"
    assert stored["args_summary"] == '{"pipeline_id": "p1"}'
    assert stored["status"] == "ok"
    assert stored["latency_ms"] == 42
    assert stored["action_id"] is None
    assert stored["confirmed"] is None
    assert stored["result_summary"] == "keys: pipelines"

    logger.log(tool="stop_pipeline", status="ok", latency_ms=1)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_audit_rolls_to_a_new_file_on_the_next_day(tmp_path: Path) -> None:
    clock = FakeAuditClock(1_700_000_000.0)
    logger = AuditLogger(str(tmp_path), tz="Asia/Shanghai", clock=clock)
    logger.log(tool="a", status="ok")
    clock.now += 86_400
    logger.log(tool="b", status="ok")

    names = sorted(path.name for path in tmp_path.glob("audit-*.jsonl"))
    assert names == ["audit-20231115.jsonl", "audit-20231116.jsonl"]


def test_audit_redacts_secrets_and_bounds_summaries(tmp_path: Path) -> None:
    logger = AuditLogger(str(tmp_path), tz="UTC", clock=FakeAuditClock())

    logger.log(
        tool="query_alerts",
        args_summary=(
            '{"note": "sk-live-SECRET-123456 Bearer abc.def.ghi '
            'rtsp://user:pass@camera.local/live password=hunter2"}'
        ),
        status="ok",
        result_summary="x" * 10_000,
    )

    text = next(tmp_path.glob("audit-*.jsonl")).read_text(encoding="utf-8")
    stored = json.loads(text)
    assert "sk-live-SECRET-123456" not in text
    assert "Bearer abc.def.ghi" not in text
    assert "user:pass@" not in text
    assert "hunter2" not in text
    assert "[redacted]" in stored["args_summary"]
    assert len(stored["args_summary"]) <= 500
    assert len(stored["result_summary"]) <= 300

    # Full conversation text is never accepted by the logger as a field.
    assert "messages" not in stored
    assert "conversation" not in stored


def test_audit_failure_is_non_fatal(tmp_path: Path) -> None:
    not_a_directory = tmp_path / "file"
    not_a_directory.write_text("x", encoding="utf-8")
    logger = AuditLogger(str(not_a_directory), clock=FakeAuditClock())

    assert logger.log(tool="list_pipelines", status="ok") is None


def test_confirm_fails_closed_when_the_audit_intent_cannot_be_written(
    tmp_path: Path,
) -> None:
    not_a_directory = tmp_path / "file"
    not_a_directory.write_text("x", encoding="utf-8")
    logger = AuditLogger(str(not_a_directory), clock=FakeAuditClock())
    backend = FakeBackend()
    llm = FakeLLM(
        [action_turn("request_stop_pipeline", {"pipeline_id": "p1"})]
    )
    actions = ActionStore(clock=FakeAuditClock())
    app = create_app(
        make_config(),
        backend=backend,
        llm=llm,
        sessions=SessionStore(ttl_s=60),
        registry=build_registry(),
        actions=actions,
        audit=logger,
    )

    with TestClient(app) as client:
        chat_response = client.post(
            "/agent/chat",
            json={"message": "停止 p1", "context": {"view": "impl"}},
            headers={"Authorization": f"Bearer {TOKEN_DEV}"},
        )
        assert chat_response.status_code == 200, chat_response.text
        body = chat_response.json()
        pending = body["pending_action"]
        assert pending is not None

        response = client.post(
            "/agent/confirm",
            json={
                "session_id": body["session_id"],
                "action_id": pending["action_id"],
                "approve": True,
            },
            headers={"Authorization": f"Bearer {TOKEN_DEV}"},
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "audit_failed"
    # No backend write happened, and the action can be retried once the audit
    # volume is fixed (it returned to pending, not executing/failed).
    assert backend.writes == []
    stored = actions.get(pending["action_id"])
    assert stored is not None
    assert stored.status == "pending"


def test_unknown_tool_name_is_bounded_and_redacted_in_audit(
    tmp_path: Path,
) -> None:
    secret = "sk-audit-toolname-SECRET-123456"
    bad_name = "unknown_tool " + secret + " " + "x" * 100
    logger = AuditLogger(
        str(tmp_path / "agent_state"),
        tz="UTC",
        clock=FakeAuditClock(1_700_000_000.0),
    )
    backend = FakeBackend()
    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[
                    ToolCall(id="call_bad", name=bad_name, arguments="{}")
                ],
            ),
            AssistantTurn(content="没有该工具。", tool_calls=[]),
        ]
    )
    app = create_app(
        make_config(),
        backend=backend,
        llm=llm,
        sessions=SessionStore(ttl_s=60),
        registry=build_registry(),
        actions=ActionStore(clock=FakeAuditClock()),
        audit=logger,
    )

    with TestClient(app) as client:
        response = client.post(
            "/agent/chat",
            json={"message": "调用工具", "context": {"view": "impl"}},
            headers={"Authorization": f"Bearer {TOKEN_DEV}"},
        )
        assert response.status_code == 200

    lines = read_audit_lines(tmp_path / "agent_state")
    assert len(lines) == 1
    line = lines[0]
    assert line["tool"] != bad_name
    assert secret not in line["tool"]
    assert "sk-" not in line["tool"]
    assert len(line["tool"]) <= TOOL_MAX
    assert line["status"] == "error"
    assert "未知工具" in line["result_summary"]
    raw = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (tmp_path / "agent_state").glob("audit-*.jsonl")
    )
    assert secret not in raw


def test_chat_and_confirm_audit_lines_never_contain_token_or_conversation(
    tmp_path: Path,
) -> None:
    logger = AuditLogger(
        str(tmp_path / "agent_state"),
        tz="UTC",
        clock=FakeAuditClock(1_700_000_000.0),
    )
    backend = FakeBackend()
    llm = FakeLLM(
        [action_turn("request_stop_pipeline", {"pipeline_id": "p1"})]
    )
    app = create_app(
        make_config(),
        backend=backend,
        llm=llm,
        sessions=SessionStore(ttl_s=60),
        registry=build_registry(),
        actions=ActionStore(clock=FakeAuditClock()),
        audit=logger,
    )
    marker = "CONVERSATION-MARKER-9f31c"

    with TestClient(app) as client:
        first = client.post(
            "/agent/chat",
            json={
                "message": f"请停止 p1，{marker}",
                "context": {"view": "impl"},
            },
            headers={"Authorization": f"Bearer {TOKEN_DEV}"},
        )
        assert first.status_code == 200
        body = first.json()
        pending = body["pending_action"]
        assert pending is not None

        second = client.post(
            "/agent/confirm",
            json={
                "session_id": body["session_id"],
                "action_id": pending["action_id"],
                "approve": True,
            },
            headers={
                "Authorization": f"Bearer {TOKEN_DEV}",
                "X-Request-Id": "req_confirm_audit_1",
            },
        )
        assert second.status_code == 200

    lines = read_audit_lines(tmp_path / "agent_state")
    assert len(lines) == 3
    create_line, intent_line, confirm_line = lines
    assert create_line["tool"] == "request_stop_pipeline"
    assert create_line["action_id"] == pending["action_id"]
    assert create_line["confirmed"] is False
    assert create_line["status"] == "ok"
    assert intent_line["tool"] == "stop_pipeline"
    assert intent_line["action_id"] == pending["action_id"]
    assert intent_line["confirmed"] is True
    assert intent_line["status"] == "intent"
    assert intent_line["result_summary"] == "pre_execution"
    assert confirm_line["tool"] == "stop_pipeline"
    assert confirm_line["action_id"] == pending["action_id"]
    assert confirm_line["confirmed"] is True
    assert confirm_line["status"] == "ok"
    assert confirm_line["result_summary"] == "已发送停止指令"
    for line in lines:
        assert REQUIRED_FIELDS <= set(line)
        assert line["session_id"] == body["session_id"]
        assert line["role"] == "dev"
        assert line["token_hash"] == auth.hash_token(TOKEN_DEV)
        assert isinstance(line["latency_ms"], int)
        assert len(line["args_summary"]) <= 500
        assert len(line["result_summary"]) <= 300
    assert create_line["request_id"] == body["request_id"]
    assert confirm_line["request_id"] == "req_confirm_audit_1"

    raw = "\n".join(json.dumps(line, ensure_ascii=False) for line in lines)
    assert TOKEN_DEV not in raw
    assert marker not in raw
    assert LLM_SECRET not in raw
    assert backend.writes == [(STOP_PATH, {"id": "p1"})]
