"""Tests for two-phase pending actions and ``POST /agent/confirm``.

Everything here is offline: backend and LLM are injected fakes, and the action
clock is driven by a fake so the 120s expiry can be tested without sleeping.
The central safety property: chat only ever creates a pending action; the
confirm route is the only path that can call a write endpoint.
"""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent import auth
from agent.actions import (
    ACK_NOTE_MAX,
    ACTION_PATHS,
    ActionError,
    ActionStore,
)
from agent.auth import hash_token
from agent.backend import BackendError
from agent.config import AgentConfig
from agent.llm import AssistantTurn, ToolCall
from agent.main import create_app
from agent.sessions import SessionStore
from agent.tools import ALL_TOOLS, READ_TOOLS, WRITE_REQUEST_TOOLS, build_registry
from agent.tools.base import ToolContext, ToolRegistry, ToolResult, ToolSpec

TOKEN_DEV = "tok-dev-actions-SECRET-0123456789"
TOKEN_IMPL = "tok-impl-actions-SECRET-0123456789"
TOKEN_OTHER = "tok-other-actions-SECRET-0123456789"
WHOAMI_PATH = "/api/v1/whoami"
STATUS_PATH = "/api/v1/pipeline/status"
STOP_PATH = "/api/v1/pipeline/stop"
START_PATH = "/api/v1/pipeline/start"
ACK_PATH = "/api/v1/alerts/ack"
ALERTS_PATH = "/api/v1/alerts"
LLM_SECRET = "sk-actions-SECRET-0123456789"
BACKEND_URL = "http://backend.test:8080"


@pytest.fixture(autouse=True)
def clear_role_cache() -> None:
    auth._role_cache.clear()
    yield
    auth._role_cache.clear()


class FakeClock:
    def __init__(self, now: float = 1_700_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeAudit:
    def __init__(self) -> None:
        self.lines: list[dict[str, Any]] = []

    def log(self, **fields: Any) -> dict[str, Any]:
        self.lines.append(dict(fields))
        return dict(fields)


class FakeBackend:
    """Reads pipeline/alert state; records the two write families separately."""

    def __init__(
        self,
        *,
        pipelines: dict[str, bool] | None = None,
        alerts: list[dict] | None = None,
        roles: dict[str, object] | None = None,
    ) -> None:
        self.pipelines = dict(pipelines or {"p1": True, "p2": False})
        self.alerts = [copy.deepcopy(item) for item in (alerts or [])]
        self.roles = (
            {TOKEN_DEV: "dev", TOKEN_IMPL: "impl", TOKEN_OTHER: "dev"}
            if roles is None
            else roles
        )
        self.calls: list[dict[str, Any]] = []
        self.writes: list[tuple[str, dict]] = []

    async def get_json(
        self,
        path: str,
        token: str,
        params: dict | None = None,
        timeout_s: float | None = None,
    ) -> dict:
        self.calls.append(
            {"method": "GET", "path": path, "params": params}
        )
        if path == WHOAMI_PATH:
            value = self.roles.get(token)
            if isinstance(value, BaseException):
                raise value
            if value is None:
                raise BackendError(401, "unauthorized", "bad token")
            return {"role": value, "auth_enabled": True}
        if path == ALERTS_PATH:
            return {
                "total": len(self.alerts),
                "items": copy.deepcopy(self.alerts),
            }
        raise AssertionError(f"unexpected backend GET: {path}")

    async def post_json(
        self,
        path: str,
        token: str,
        body: dict,
        timeout_s: float | None = None,
    ) -> dict:
        self.calls.append({"method": "POST", "path": path, "body": copy.deepcopy(body)})
        if path == STATUS_PATH:
            pipeline_id = body["id"]
            if pipeline_id not in self.pipelines:
                raise BackendError(404, "not_found", "Pipeline not found")
            return {"id": pipeline_id, "running": self.pipelines[pipeline_id]}
        if path == STOP_PATH:
            self.writes.append((path, copy.deepcopy(body)))
            self.pipelines[body["id"]] = False
            return {"status": "ok", "id": body["id"], "running": False}
        if path == START_PATH:
            self.writes.append((path, copy.deepcopy(body)))
            self.pipelines[body["id"]] = True
            return {"status": "ok", "id": body["id"], "running": True}
        if path == ACK_PATH:
            self.writes.append((path, copy.deepcopy(body)))
            for item in self.alerts:
                if item.get("uid") == body["uid"]:
                    item["proc"] = body["proc"]
            return {"status": "ok", "uid": body["uid"], "proc": body["proc"]}
        raise AssertionError(f"unexpected backend POST: {path}")


class FakeLLM:
    def __init__(self, turns: list) -> None:
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    async def probe_tools(self) -> bool:
        return True

    async def chat(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "tools": tools,
            }
        )
        if not self._turns:
            raise AssertionError("FakeLLM received an unexpected extra chat call")
        turn = self._turns.pop(0)
        if isinstance(turn, BaseException):
            raise turn
        return turn


def make_config(**overrides: Any) -> AgentConfig:
    values: dict[str, Any] = {
        "backend_url": BACKEND_URL,
        "llm_base_url": "http://llm.test/v1",
        "llm_api_key": LLM_SECRET,
        "llm_model": "tool-model",
    }
    values.update(overrides)
    return AgentConfig(**values)


def text_turn(text: str) -> AssistantTurn:
    return AssistantTurn(content=text, tool_calls=[])


def action_turn(name: str, arguments: dict | str) -> AssistantTurn:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return AssistantTurn(
        content=None,
        tool_calls=[ToolCall(id=f"call_{name}", name=name, arguments=raw)],
    )


def make_app(
    *,
    backend: FakeBackend | None = None,
    llm: FakeLLM | None = None,
    sessions: SessionStore | None = None,
    actions: ActionStore | None = None,
    audit: FakeAudit | None = None,
    registry: ToolRegistry | None = None,
    config: AgentConfig | None = None,
    **overrides: Any,
):
    backend = backend if backend is not None else FakeBackend()
    llm = llm if llm is not None else FakeLLM([text_turn("好的。")])
    actions = actions if actions is not None else ActionStore(clock=FakeClock())
    audit = audit if audit is not None else FakeAudit()
    app = create_app(
        config if config is not None else make_config(),
        backend=backend,
        llm=llm,
        sessions=sessions,
        registry=registry if registry is not None else build_registry(),
        actions=actions,
        audit=audit,
        **overrides,
    )
    return app, backend, llm, actions, audit


def chat(
    client: TestClient,
    *,
    token: str = TOKEN_DEV,
    message: str = "停止 p1",
    session_id: str | None = None,
):
    body: dict[str, Any] = {"message": message, "context": {"view": "impl"}}
    if session_id is not None:
        body["session_id"] = session_id
    return client.post(
        "/agent/chat", json=body, headers={"Authorization": f"Bearer {token}"}
    )


def confirm(
    client: TestClient,
    *,
    session_id: str,
    action_id: str,
    approve: bool = True,
    token: str = TOKEN_DEV,
    extra: dict | None = None,
):
    body: dict[str, Any] = {
        "session_id": session_id,
        "action_id": action_id,
        "approve": approve,
    }
    if extra:
        body.update(extra)
    return client.post(
        "/agent/confirm",
        json=body,
        headers={"Authorization": f"Bearer {token}"},
    )


def create_stop_pending(client: TestClient, *, token: str = TOKEN_DEV):
    response = chat(client, token=token, message="停止 p1")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["pending_action"] is not None
    return body["session_id"], body["pending_action"]


# --------------------------------------------------------------------------- #
# create: pending only, no write
# --------------------------------------------------------------------------- #


def test_request_stop_creates_pending_action_and_never_writes() -> None:
    audit = FakeAudit()
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, actions, audit = make_app(
        backend=backend, llm=llm, audit=audit
    )

    with TestClient(app) as client:
        response = chat(client)

    assert response.status_code == 200
    body = response.json()
    pending = body["pending_action"]
    assert pending is not None
    assert set(pending) == {
        "action_id",
        "tool",
        "target",
        "title",
        "detail",
        "expires_at",
    }
    assert pending["action_id"].startswith("act_")
    assert pending["tool"] == "stop_pipeline"
    assert pending["target"] == "p1"
    assert "停止" in pending["title"]
    assert "运行中" in pending["detail"]
    assert isinstance(pending["expires_at"], int)
    assert pending["expires_at"] > 0

    assert body["reply"] == "请确认下面的操作，确认后才会执行。"
    assert len(body["cards"]) == 1
    assert body["cards"][0]["type"] == "confirm"
    assert body["cards"][0]["data"] == pending

    # Chat created the action; it did not execute it.
    assert backend.writes == []
    assert all(
        call["path"] != STOP_PATH for call in backend.calls
    )
    stored = actions.get(pending["action_id"])
    assert stored is not None
    assert stored.status == "pending"
    assert stored.request_id == body["request_id"]
    assert stored.role == "dev"
    assert stored.token_hash == hash_token(TOKEN_DEV)

    # Audit: a tool call line with the action id and confirmed=false.
    assert len(audit.lines) == 1
    line = audit.lines[0]
    assert line["tool"] == "request_stop_pipeline"
    assert line["action_id"] == pending["action_id"]
    assert line["confirmed"] is False
    assert line["status"] == "ok"
    assert "p1" in line["args_summary"]
    assert TOKEN_DEV not in json.dumps(line, ensure_ascii=False)


def test_chat_text_cannot_confirm_or_execute_a_pending_action() -> None:
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM(
        [
            action_turn("request_stop_pipeline", {"pipeline_id": "p1"}),
            text_turn("已收到确认。"),
        ]
    )
    app, backend, _, actions, _ = make_app(backend=backend, llm=llm)

    with TestClient(app) as client:
        first = chat(client, message="停止 p1")
        session_id = first.json()["session_id"]
        action_id = first.json()["pending_action"]["action_id"]

        second = chat(client, session_id=session_id, message="确认")

    assert second.status_code == 200
    assert second.json()["reply"] == "已收到确认。"
    assert second.json()["pending_action"] is None
    assert backend.writes == []
    assert actions.get(action_id).status == "pending"


def test_pipeline_noop_at_create_returns_no_pending_action() -> None:
    audit = FakeAudit()
    backend = FakeBackend(pipelines={"p2": False})
    llm = FakeLLM(
        [action_turn("request_stop_pipeline", {"pipeline_id": "p2"})]
    )
    app, backend, _, actions, audit = make_app(
        backend=backend, llm=llm, audit=audit
    )

    with TestClient(app) as client:
        response = chat(client, message="停止 p2")

    assert response.status_code == 200
    body = response.json()
    assert body["pending_action"] is None
    assert body["reply"] == "管线已停止，无需重复操作"
    assert body["cards"][0]["type"] == "action_result"
    assert body["cards"][0]["data"]["status"] == "noop"
    assert body["trace"][0]["tool"] == "request_stop_pipeline"
    assert body["trace"][0]["status"] == "error"
    assert body["trace"][0]["error"] == "管线已停止，无需重复操作"
    assert backend.writes == []
    assert actions._actions == {}
    # A no-op created nothing, but it is audited as an error rather than a
    # successful stop request.
    assert len(audit.lines) == 1
    assert audit.lines[0]["status"] == "error"
    assert audit.lines[0]["action_id"] is None
    assert audit.lines[0]["result_summary"] == "管线已停止，无需重复操作"


def test_unknown_pipeline_is_a_tool_error_not_a_pending_action() -> None:
    audit = FakeAudit()
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM(
        [
            action_turn("request_stop_pipeline", {"pipeline_id": "missing"}),
            text_turn("没有找到该管线。"),
        ]
    )
    app, backend, _, actions, audit = make_app(
        backend=backend, llm=llm, audit=audit
    )

    with TestClient(app) as client:
        response = chat(client, message="停止 missing")

    assert response.status_code == 200
    body = response.json()
    assert body["pending_action"] is None
    assert body["reply"] == "没有找到该管线。"
    assert body["trace"][0]["tool"] == "request_stop_pipeline"
    assert body["trace"][0]["status"] == "error"
    assert "不存在" in body["trace"][0]["error"]
    assert backend.writes == []
    assert actions._actions == {}
    assert len(audit.lines) == 1
    assert audit.lines[0]["status"] == "error"
    assert audit.lines[0]["action_id"] is None
    assert "不存在" in audit.lines[0]["result_summary"]


# --------------------------------------------------------------------------- #
# confirm: cancel / approve / idempotency
# --------------------------------------------------------------------------- #


def test_confirm_approve_false_cancels_without_writing() -> None:
    audit = FakeAudit()
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, actions, audit = make_app(
        backend=backend, llm=llm, audit=audit
    )

    with TestClient(app) as client:
        session_id, pending = create_stop_pending(client)
        response = confirm(
            client,
            session_id=session_id,
            action_id=pending["action_id"],
            approve=False,
        )
        repeated = confirm(
            client,
            session_id=session_id,
            action_id=pending["action_id"],
            approve=False,
        )

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["card"]["type"] == "action_result"
    assert body["card"]["data"]["action_id"] == pending["action_id"]
    assert body["card"]["data"]["status"] == "cancelled"
    assert body["message"] == "已取消操作"
    assert repeated.status_code == 200
    assert repeated.json()["card"]["data"]["status"] == "cancelled"
    assert backend.writes == []
    assert actions.get(pending["action_id"]).status == "cancelled"

    last = audit.lines[-1]
    assert last["tool"] == "stop_pipeline"
    assert last["action_id"] == pending["action_id"]
    assert last["status"] == "cancelled"
    assert last["confirmed"] is False


def test_confirm_approve_true_executes_once_and_is_idempotent() -> None:
    audit = FakeAudit()
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, actions, audit = make_app(
        backend=backend, llm=llm, audit=audit
    )

    with TestClient(app) as client:
        session_id, pending = create_stop_pending(client)
        first = confirm(
            client, session_id=session_id, action_id=pending["action_id"]
        )
        second = confirm(
            client, session_id=session_id, action_id=pending["action_id"]
        )

    assert first.status_code == 200
    body = first.json()
    assert body["ok"] is True
    assert body["card"]["type"] == "action_result"
    assert body["card"]["data"]["status"] == "ok"
    assert body["card"]["data"]["action_id"] == pending["action_id"]
    assert body["message"] == "已发送停止指令"

    assert second.status_code == 200
    assert second.json()["card"]["data"] == body["card"]["data"]
    assert second.json()["message"] == body["message"]

    # Exactly one write, with the frozen exact payload.
    assert backend.writes == [(STOP_PATH, {"id": "p1"})]
    assert actions.get(pending["action_id"]).status == "ok"

    confirmed_line = audit.lines[-1]
    assert confirmed_line["tool"] == "stop_pipeline"
    assert confirmed_line["action_id"] == pending["action_id"]
    assert confirmed_line["status"] == "ok"
    assert confirmed_line["confirmed"] is True
    assert confirmed_line["result_summary"] == "已发送停止指令"
    assert isinstance(confirmed_line["latency_ms"], int)


def test_confirm_approve_true_after_cancel_is_rejected_without_execution() -> None:
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, _actions, _ = make_app(backend=backend, llm=llm)

    with TestClient(app) as client:
        session_id, pending = create_stop_pending(client)
        confirm(
            client,
            session_id=session_id,
            action_id=pending["action_id"],
            approve=False,
        )
        response = confirm(
            client, session_id=session_id, action_id=pending["action_id"]
        )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "action_cancelled"
    assert set(response.json()) == {"error"}
    assert backend.writes == []


def test_expired_action_is_409_and_never_executes() -> None:
    clock = FakeClock()
    actions = ActionStore(ttl_s=120, clock=clock)
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, actions, _ = make_app(
        backend=backend, llm=llm, actions=actions
    )

    with TestClient(app) as client:
        session_id, pending = create_stop_pending(client)
        clock.advance(121)
        response = confirm(
            client, session_id=session_id, action_id=pending["action_id"]
        )
        cancelled = confirm(
            client,
            session_id=session_id,
            action_id=pending["action_id"],
            approve=False,
        )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "action_expired"
    assert cancelled.status_code == 409
    assert cancelled.json()["error"]["code"] == "action_expired"
    assert backend.writes == []
    assert actions.get(pending["action_id"]).status == "expired"


# --------------------------------------------------------------------------- #
# confirmation binding matrix
# --------------------------------------------------------------------------- #


def test_confirm_is_bound_to_session_token_hash_and_role() -> None:
    backend = FakeBackend(pipelines={"p1": True})
    sessions = SessionStore(ttl_s=60)
    actions = ActionStore(clock=FakeClock())
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, actions, _ = make_app(
        backend=backend, llm=llm, actions=actions, sessions=sessions
    )

    with TestClient(app) as client:
        session_id, pending = create_stop_pending(client)
        action_id = pending["action_id"]

        other_session = sessions.get_or_create(
            None, hash_token(TOKEN_DEV), "dev"
        ).session_id
        wrong_session = confirm(
            client, session_id=other_session, action_id=action_id
        )

        foreign_session = sessions.get_or_create(
            None, hash_token(TOKEN_OTHER), "dev"
        ).session_id
        foreign_token = confirm(
            client,
            token=TOKEN_OTHER,
            session_id=foreign_session,
            action_id=action_id,
        )

        # A session id paired with the wrong token fails the session check.
        stolen_session = confirm(
            client, token=TOKEN_OTHER, session_id=session_id, action_id=action_id
        )

        unknown = confirm(
            client, session_id=session_id, action_id="act_does_not_exist"
        )

    assert wrong_session.status_code == 403
    assert wrong_session.json()["error"]["code"] == "action_forbidden"
    assert foreign_token.status_code == 403
    assert foreign_token.json()["error"]["code"] == "action_forbidden"
    assert stolen_session.status_code == 403
    assert stolen_session.json()["error"]["code"] == "invalid_session"
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "action_not_found"
    assert backend.writes == []
    assert actions.get(action_id).status == "pending"


async def test_store_rejects_a_different_role() -> None:
    backend = FakeBackend(pipelines={"p1": True})
    actions = ActionStore(clock=FakeClock())
    action = actions.create(
        session_id="s_role",
        token_hash=hash_token(TOKEN_DEV),
        role="dev",
        tool="stop_pipeline",
        target="p1",
        title="停止管线 p1",
        detail="当前运行中",
        args={"id": "p1"},
        request_id="r_role",
    )

    with pytest.raises(ActionError) as excinfo:
        await actions.confirm(
            action.action_id,
            session_id="s_role",
            token_hash=hash_token(TOKEN_DEV),
            role="impl",
            backend=backend,
            token=TOKEN_DEV,
        )

    assert excinfo.value.status_code == 403
    assert excinfo.value.code == "action_forbidden"
    assert backend.writes == []


def test_confirm_rejects_arbitrary_tool_and_args_fields() -> None:
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, actions, _ = make_app(backend=backend, llm=llm)

    with TestClient(app) as client:
        session_id, pending = create_stop_pending(client)
        response = confirm(
            client,
            session_id=session_id,
            action_id=pending["action_id"],
            extra={
                "tool": "start_pipeline",
                "args": {"id": "p9"},
                "target": "p9",
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert backend.writes == []
    assert actions.get(pending["action_id"]).status == "pending"


# --------------------------------------------------------------------------- #
# exact payloads + ack bound
# --------------------------------------------------------------------------- #


def test_start_stop_ack_use_exact_frozen_payloads() -> None:
    backend = FakeBackend(
        pipelines={"p1": True, "p2": False},
        alerts=[
            {
                "uid": "a1",
                "pipeline": "p1",
                "type": "person_intrusion",
                "proc": "new",
            }
        ],
    )
    llm = FakeLLM(
        [
            action_turn("request_start_pipeline", {"pipeline_id": "p2"}),
            action_turn("request_stop_pipeline", {"pipeline_id": "p1"}),
            action_turn(
                "request_ack_alert",
                {"uid": "a1", "note": "现场已核实 x" * 40},
            ),
        ]
    )
    app, backend, _, _actions, _ = make_app(backend=backend, llm=llm)

    with TestClient(app) as client:
        first = chat(client, message="启动 p2")
        start_body = first.json()
        start_session = start_body["session_id"]
        start_action = start_body["pending_action"]
        assert start_action["tool"] == "start_pipeline"
        start_confirm = confirm(
            client, session_id=start_session, action_id=start_action["action_id"]
        )

        second = chat(client, message="停止 p1")
        stop_body = second.json()
        stop_session = stop_body["session_id"]
        stop_action = stop_body["pending_action"]
        stop_confirm = confirm(
            client, session_id=stop_session, action_id=stop_action["action_id"]
        )

        third = chat(client, message="确认告警 a1")
        ack_body = third.json()
        ack_session = ack_body["session_id"]
        ack_action = ack_body["pending_action"]
        ack_confirm = confirm(
            client, session_id=ack_session, action_id=ack_action["action_id"]
        )

    assert start_confirm.status_code == 200
    assert start_confirm.json()["message"] == "已发送启动指令"
    assert stop_confirm.status_code == 200
    assert stop_confirm.json()["message"] == "已发送停止指令"
    assert ack_confirm.status_code == 200
    assert ack_confirm.json()["message"] == "已确认告警"

    assert backend.writes == [
        (START_PATH, {"id": "p2"}),
        (STOP_PATH, {"id": "p1"}),
        (
            ACK_PATH,
            {
                "uid": "a1",
                "proc": "ack",
                "note": ("现场已核实 x" * 40)[:ACK_NOTE_MAX],
                "by": "agent",
                "expected_proc": "new",
            },
        ),
    ]


def test_ack_without_note_sends_empty_note_and_bounds_long_notes() -> None:
    backend = FakeBackend(
        alerts=[
            {"uid": "a1", "pipeline": "p1", "type": "fall", "proc": "new"},
            {"uid": "a2", "pipeline": "p1", "type": "fall", "proc": "new"},
        ]
    )
    llm = FakeLLM(
        [
            action_turn("request_ack_alert", {"uid": "a1"}),
            action_turn("request_ack_alert", {"uid": "a2", "note": "n" * 500}),
        ]
    )
    app, backend, _, actions, _ = make_app(backend=backend, llm=llm)

    with TestClient(app) as client:
        first = chat(client, message="确认 a1")
        first_body = first.json()
        confirm(
            client,
            session_id=first_body["session_id"],
            action_id=first_body["pending_action"]["action_id"],
        )

        second = chat(client, message="确认 a2")
        second_body = second.json()
        stored = actions.get(second_body["pending_action"]["action_id"])
        assert len(stored.args["note"]) == ACK_NOTE_MAX
        confirm(
            client,
            session_id=second_body["session_id"],
            action_id=second_body["pending_action"]["action_id"],
        )

    assert backend.writes == [
        (ACK_PATH, {"uid": "a1", "proc": "ack", "note": "", "by": "agent", "expected_proc": "new"}),
        (
            ACK_PATH,
            {"uid": "a2", "proc": "ack", "note": "n" * ACK_NOTE_MAX, "by": "agent", "expected_proc": "new"},
        ),
    ]


@pytest.mark.parametrize("proc", ["resolve", "dismiss"])
def test_closed_alert_cannot_be_queued_for_ack(proc: str) -> None:
    backend = FakeBackend(alerts=[{"uid": "a1", "proc": proc}])
    llm = FakeLLM([
        action_turn("request_ack_alert", {"uid": "a1"}),
        AssistantTurn(content="告警已处理"),
    ])
    app, backend, _, _, _ = make_app(backend=backend, llm=llm)
    with TestClient(app) as client:
        response = chat(client, message="确认 a1")
    assert response.json()["pending_action"] is None
    assert backend.writes == []


def test_ack_of_already_acked_alert_is_a_noop() -> None:
    backend = FakeBackend(
        alerts=[
            {"uid": "a1", "pipeline": "p1", "type": "fall", "proc": "ack"}
        ]
    )
    llm = FakeLLM([action_turn("request_ack_alert", {"uid": "a1"})])
    app, backend, _, _actions, _ = make_app(backend=backend, llm=llm)

    with TestClient(app) as client:
        response = chat(client, message="确认 a1")

    body = response.json()
    assert body["pending_action"] is None
    assert body["reply"] == "告警已是确认状态，无需重复操作"
    assert backend.writes == []


# --------------------------------------------------------------------------- #
# state is rechecked at execute time
# --------------------------------------------------------------------------- #


def test_execute_rechecks_target_state_and_noops_when_already_changed() -> None:
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, actions, _ = make_app(backend=backend, llm=llm)

    with TestClient(app) as client:
        session_id, pending = create_stop_pending(client)
        backend.pipelines["p1"] = False  # someone else stopped it
        response = confirm(
            client, session_id=session_id, action_id=pending["action_id"]
        )
        repeated = confirm(
            client, session_id=session_id, action_id=pending["action_id"]
        )

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["card"]["data"]["status"] == "noop"
    assert body["message"] == "管线已停止，无需重复操作"
    assert repeated.status_code == 200
    assert repeated.json()["card"]["data"]["status"] == "noop"
    assert backend.writes == []
    assert actions.get(pending["action_id"]).status == "noop"


# --------------------------------------------------------------------------- #
# carry-forward: orphan pending actions on timeout
# --------------------------------------------------------------------------- #


class RecordingSessionStore(SessionStore):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.created: list[str] = []

    def get_or_create(self, session_id, token_hash, role):
        session = super().get_or_create(session_id, token_hash, role)
        self.created.append(session.session_id)
        return session


def test_timeout_cancels_a_pending_action_created_by_a_hung_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.chat.CHAT_DEADLINE_S", 0.05)
    actions = ActionStore(clock=FakeClock())
    created: list[str] = []

    async def create_then_hang(args: dict, ctx: ToolContext) -> ToolResult:
        action = ctx.actions.create(
            session_id=ctx.session.session_id,
            token_hash=ctx.session.token_hash,
            role=ctx.role,
            tool="stop_pipeline",
            target="p1",
            title="停止管线 p1",
            detail="当前运行中",
            args={"id": "p1"},
            request_id=ctx.request_id,
        )
        created.append(action.action_id)
        await asyncio.sleep(5)
        return ToolResult(
            data={"status": "pending_confirmation"},
            pending_action=action.public(),
        )

    registry = ToolRegistry(
        [
            ToolSpec(
                name="request_stop_pipeline",
                description="Request a stop.",
                parameters={"type": "object", "properties": {}},
                roles=frozenset({"dev", "impl"}),
                read_only=False,
                handler=create_then_hang,
            )
        ]
    )
    sessions = SessionStore(ttl_s=60)
    session = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, actions, audit = make_app(
        backend=backend,
        llm=llm,
        sessions=sessions,
        actions=actions,
        registry=registry,
    )

    with TestClient(app) as client:
        response = chat(
            client, session_id=session.session_id, message="停止 p1"
        )
        # The orphan must not be confirmable either.
        assert len(created) == 1
        confirm_response = confirm(
            client, session_id=session.session_id, action_id=created[0]
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "request_timeout"
    assert created and actions.get(created[0]).status == "cancelled"
    assert confirm_response.status_code == 409
    assert confirm_response.json()["error"]["code"] == "action_cancelled"
    assert backend.writes == []
    assert any(
        line["tool"] == "action_cleanup" and line["status"] == "cancelled"
        for line in audit.lines
    )


def test_failed_turn_removes_a_brand_new_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.chat.CHAT_DEADLINE_S", 0.05)

    class SlowLLM(FakeLLM):
        async def chat(self, messages, tools):
            self.calls.append({"messages": messages})
            await asyncio.sleep(5)
            return text_turn("太晚了")

    sessions = RecordingSessionStore(ttl_s=60)
    llm = SlowLLM([])
    app, _, _, _, _ = make_app(llm=llm, sessions=sessions)
    token_hash = hash_token(TOKEN_DEV)

    with TestClient(app) as client:
        response = chat(client, message="新会话超时")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "request_timeout"
    assert len(sessions.created) == 1
    assert sessions.get(sessions.created[0], token_hash) is None


def test_timeout_keeps_an_existing_session_but_rolls_it_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.chat.CHAT_DEADLINE_S", 0.05)

    class SlowLLM(FakeLLM):
        async def chat(self, messages, tools):
            await asyncio.sleep(5)
            return text_turn("太晚了")

    sessions = SessionStore(ttl_s=60)
    session = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    session.messages.append({"role": "assistant", "content": "旧回答"})
    app, _, _, _, _ = make_app(llm=SlowLLM([]), sessions=sessions)

    with TestClient(app) as client:
        response = chat(client, session_id=session.session_id, message="超时")

    assert response.status_code == 503
    stored = sessions.get(session.session_id, hash_token(TOKEN_DEV))
    assert stored is not None
    assert stored.messages == [{"role": "assistant", "content": "旧回答"}]


# --------------------------------------------------------------------------- #
# closed action surface
# --------------------------------------------------------------------------- #


def test_action_store_only_knows_start_stop_ack() -> None:
    assert set(ACTION_PATHS) == {
        "start_pipeline",
        "stop_pipeline",
        "ack_alert",
    }
    assert ActionStore().ttl_s == 120.0
    for forbidden in (
        "delete_pipeline",
        "build_pipeline",
        "save_config",
        "templates_save",
    ):
        assert forbidden not in ACTION_PATHS

    store = ActionStore(clock=FakeClock())
    with pytest.raises(ValueError):
        store.create(
            session_id="s1",
            token_hash=hash_token(TOKEN_DEV),
            role="dev",
            tool="delete_pipeline",
            target="p1",
            title="删除管线 p1",
            detail="",
            args={"id": "p1"},
        )


def test_confirm_requires_auth_and_known_session() -> None:
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, _, _ = make_app(backend=backend, llm=llm)

    with TestClient(app) as client:
        session_id, pending = create_stop_pending(client)
        missing = client.post(
            "/agent/confirm",
            json={
                "session_id": session_id,
                "action_id": pending["action_id"],
                "approve": True,
            },
        )
        bad_token = confirm(
            client,
            token="tok-invalid-actions-SECRET",
            session_id=session_id,
            action_id=pending["action_id"],
        )

    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "unauthorized"
    assert bad_token.status_code == 401
    assert backend.writes == []


def test_no_auth_deployment_can_chat_and_confirm_anonymously() -> None:
    backend = FakeBackend(pipelines={"p1": True}, roles={"": "dev"})
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, actions, _ = make_app(backend=backend, llm=llm)

    with TestClient(app) as client:
        response = client.post(
            "/agent/chat",
            json={"message": "停止 p1", "context": {"view": "impl"}},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        pending = body["pending_action"]
        confirmed = client.post(
            "/agent/confirm",
            json={
                "session_id": body["session_id"],
                "action_id": pending["action_id"],
                "approve": True,
            },
        )

    assert confirmed.status_code == 200
    assert confirmed.json()["card"]["data"]["status"] == "ok"
    assert actions.get(pending["action_id"]).token_hash == hash_token("")
    assert backend.writes == [(STOP_PATH, {"id": "p1"})]


def test_impl_role_can_request_and_confirm() -> None:
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, actions, _ = make_app(backend=backend, llm=llm)

    with TestClient(app) as client:
        response = chat(client, token=TOKEN_IMPL, message="停止 p1")
        body = response.json()
        pending = body["pending_action"]
        confirmed = confirm(
            client,
            token=TOKEN_IMPL,
            session_id=body["session_id"],
            action_id=pending["action_id"],
        )

    assert response.status_code == 200
    assert confirmed.status_code == 200
    assert confirmed.json()["card"]["data"]["status"] == "ok"
    assert actions.get(pending["action_id"]).role == "impl"
    assert backend.writes == [(STOP_PATH, {"id": "p1"})]


def test_execution_failure_returns_a_failed_card_and_is_audited() -> None:
    audit = FakeAudit()
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM([action_turn("request_stop_pipeline", {"pipeline_id": "p1"})])
    app, backend, _, actions, audit = make_app(
        backend=backend, llm=llm, audit=audit
    )

    with TestClient(app) as client:
        session_id, pending = create_stop_pending(client)
        del backend.pipelines["p1"]
        response = confirm(
            client, session_id=session_id, action_id=pending["action_id"]
        )

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    assert body["card"]["type"] == "action_result"
    assert body["card"]["data"]["status"] == "failed"
    assert "无法确认目标当前状态" in body["message"]
    assert backend.writes == []
    assert actions.get(pending["action_id"]).status == "failed"
    last = audit.lines[-1]
    assert last["status"] == "failed"
    assert last["confirmed"] is True
    assert "无法确认目标当前状态" in last["result_summary"]


@pytest.mark.parametrize("changed", ["ack", "resolve", "dismiss"])
def test_execute_rechecks_ack_state(changed: str) -> None:
    backend = FakeBackend(
        alerts=[
            {"uid": "a1", "pipeline": "p1", "type": "fall", "proc": "new"}
        ]
    )
    llm = FakeLLM([action_turn("request_ack_alert", {"uid": "a1"})])
    app, backend, _, actions, _ = make_app(backend=backend, llm=llm)

    with TestClient(app) as client:
        response = chat(client, message="确认 a1")
        body = response.json()
        backend.alerts[0]["proc"] = changed
        confirmed = confirm(
            client,
            session_id=body["session_id"],
            action_id=body["pending_action"]["action_id"],
        )

    assert confirmed.status_code == 200
    assert confirmed.json()["ok"] is (changed == "ack")
    expected = "noop" if changed == "ack" else "failed"
    assert confirmed.json()["card"]["data"]["status"] == expected
    assert ("无需重复" if changed == "ack" else "已变化") in confirmed.json()["message"]
    assert backend.writes == []
    assert actions.get(body["pending_action"]["action_id"]).status == expected


def test_registry_exposes_the_three_action_tools_only() -> None:
    action_names = [spec.name for spec in WRITE_REQUEST_TOOLS]
    assert action_names == [
        "request_start_pipeline",
        "request_stop_pipeline",
        "request_ack_alert",
    ]
    assert all(spec.read_only is False for spec in WRITE_REQUEST_TOOLS)
    assert all(spec.read_only is True for spec in READ_TOOLS)
    assert all(spec.name not in {spec.name for spec in READ_TOOLS} for spec in WRITE_REQUEST_TOOLS)
    assert len(ALL_TOOLS) == len(READ_TOOLS) + len(WRITE_REQUEST_TOOLS)
    for role in ("dev", "impl"):
        names = {
            spec["function"]["name"] for spec in build_registry().specs(role)
        }
        assert set(action_names) <= names


def test_denied_tool_is_audited_as_error() -> None:
    async def handler(args: dict, ctx: ToolContext) -> ToolResult:
        return ToolResult(data={"ok": True})

    registry = ToolRegistry(
        [
            ToolSpec(
                name="dev_only_read",
                description="Dev-only test tool.",
                parameters={"type": "object", "properties": {}},
                roles=frozenset({"dev"}),
                read_only=True,
                handler=handler,
            )
        ]
    )
    audit = FakeAudit()
    backend = FakeBackend(pipelines={"p1": True})
    llm = FakeLLM(
        [action_turn("dev_only_read", {}), text_turn("无权调用该工具。")]
    )
    app, backend, _, _, audit = make_app(
        backend=backend, llm=llm, registry=registry, audit=audit
    )

    with TestClient(app) as client:
        response = chat(client, token=TOKEN_IMPL, message="调用工具")

    assert response.status_code == 200
    body = response.json()
    assert body["trace"][0]["tool"] == "dev_only_read"
    assert body["trace"][0]["status"] == "error"
    assert "无权调用工具" in body["trace"][0]["error"]
    assert backend.writes == []
    assert len(audit.lines) == 1
    assert audit.lines[0]["tool"] == "dev_only_read"
    assert audit.lines[0]["status"] == "error"
    assert "无权调用工具" in audit.lines[0]["result_summary"]
