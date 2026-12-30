"""Tests for the ``POST /agent/chat`` orchestration and read-tool registry.

Every test is offline: the backend, LLM, session store, and registry are fakes
injected through :func:`agent.main.create_app`. Nothing here calls a real
network or model.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from agent import __version__, auth
from agent.auth import hash_token
from agent.backend import BackendError
from agent.chat import (
    CHAT_DEADLINE_S,
    CONCURRENCY_LIMIT,
    RATE_LIMIT_MAX,
    SessionRateLimiter,
)
from agent.config import AgentConfig
from agent.llm import AssistantTurn, LLMClient, ToolCall
from agent.main import create_app
from agent.sessions import SessionStore
from agent.tools import READ_TOOLS, build_read_registry
from agent.tools import alerts as alerts_tools
from agent.tools import catalog as catalog_tools
from agent.tools import evidence as evidence_tools
from agent.tools import logs as logs_tools
from agent.tools import pipelines as pipelines_tools
from agent.tools import report as report_tools
from agent.tools import system as system_tools
from agent.tools.base import (
    ALL_ROLES,
    ToolContext,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)

TOKEN_DEV = "tok-dev-chat-SECRET-0123456789"
TOKEN_IMPL = "tok-impl-chat-SECRET-0123456789"
TOKEN_OTHER = "tok-other-chat-SECRET-0123456789"
TOKEN_BAD = "tok-invalid-chat-SECRET-0123456789"
LLM_SECRET = "sk-chat-SECRET-0123456789"
BACKEND_URL = "http://backend.test:8080"
WHOAMI_PATH = "/api/v1/whoami"


@pytest.fixture(autouse=True)
def clear_role_cache() -> None:
    """Each test starts with an empty role cache (tokens repeat across tests)."""

    auth._role_cache.clear()
    yield
    auth._role_cache.clear()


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


class FakeBackend:
    """Canned whoami/health responses; records every call and any write."""

    def __init__(self, roles: dict[str, object] | None = None) -> None:
        self.roles: dict[str, object] = (
            {
                TOKEN_DEV: "dev",
                TOKEN_IMPL: "impl",
                TOKEN_OTHER: "dev",
            }
            if roles is None
            else roles
        )
        self.calls: list[dict[str, Any]] = []
        self.writes: list[tuple[str, dict]] = []
        self.health_error: BaseException | None = None

    async def get_json(
        self,
        path: str,
        token: str,
        params: dict | None = None,
        timeout_s: float | None = None,
    ) -> dict:
        self.calls.append(
            {"path": path, "token": token, "params": params, "timeout_s": timeout_s}
        )
        if path == WHOAMI_PATH:
            value = self.roles.get(token)
            if isinstance(value, BaseException):
                raise value
            if value is None:
                raise BackendError(401, "unauthorized", "bad token")
            return {"role": value, "auth_enabled": True}
        if path == "/health":
            if self.health_error is not None:
                raise self.health_error
            return {"status": "healthy"}
        raise AssertionError(f"unexpected backend GET: {path}")

    async def post_json(
        self,
        path: str,
        token: str,
        body: dict,
        timeout_s: float | None = None,
    ) -> dict:
        if path == "/api/v1/pipeline/status":
            # A status probe is a read; it is not one of the write families.
            self.calls.append(
                {"path": path, "token": token, "body": body, "timeout_s": timeout_s}
            )
            return {"id": body.get("id"), "running": True}
        self.writes.append((path, body))
        raise AssertionError(f"task 13 reads only; chat must never write: {path}")


class FakeLLM:
    """Scripted LLM: each response is a turn, an exception, or a callable."""

    def __init__(
        self,
        turns: list,
        usage: dict | None = None,
        probe: bool = True,
        probe_error: BaseException | None = None,
    ) -> None:
        self._turns = list(turns)
        self._usage = usage if usage is not None else {
            "prompt_tokens": 5,
            "completion_tokens": 2,
        }
        self.probe_result = probe
        self.probe_error = probe_error
        self.probe_calls = 0
        self.calls: list[dict[str, Any]] = []
        self.last_usage: dict[str, Any] = {}

    async def probe_tools(self) -> bool:
        self.probe_calls += 1
        if self.probe_error is not None:
            raise self.probe_error
        return self.probe_result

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
        if callable(turn):
            turn = await turn(messages, tools)
        self.last_usage = dict(self._usage)
        return turn


class FakeAudit:
    """In-memory audit sink; tests must not write into the repo state dir."""

    def __init__(self) -> None:
        self.lines: list[dict[str, Any]] = []

    def log(self, **fields: Any) -> dict[str, Any]:
        self.lines.append(dict(fields))
        return dict(fields)


def make_app(
    *,
    backend: FakeBackend | None = None,
    llm: Any | None = None,
    sessions: SessionStore | None = None,
    registry: ToolRegistry | None = None,
    config: AgentConfig | None = None,
    **overrides: Any,
):
    backend = backend if backend is not None else FakeBackend()
    llm = llm if llm is not None else FakeLLM([text_turn("好的。")])
    if "audit" not in overrides:
        overrides["audit"] = FakeAudit()
    app = create_app(
        config if config is not None else make_config(),
        backend=backend,
        llm=llm,
        sessions=sessions,
        registry=registry,
        **overrides,
    )
    return app, backend, llm


def chat(
    client: TestClient,
    *,
    token: str | None = TOKEN_DEV,
    message: str = "你好",
    context: dict | None = None,
    session_id: str | None = None,
    headers: dict | None = None,
):
    body: dict[str, Any] = {
        "message": message,
        "context": context if context is not None else {"view": "impl"},
    }
    if session_id is not None:
        body["session_id"] = session_id
    request_headers = dict(headers or {})
    if token is not None and "Authorization" not in request_headers:
        request_headers["Authorization"] = f"Bearer {token}"
    return client.post("/agent/chat", json=body, headers=request_headers)


def echo_spec(seen: list[ToolContext] | None = None) -> ToolSpec:
    async def handler(args: dict, ctx: ToolContext) -> ToolResult:
        if seen is not None:
            seen.append(ctx)
        return ToolResult(
            data={"echo": args},
            card={"type": "echo", "title": "回声", "data": args},
        )

    return ToolSpec(
        name="read_echo",
        description="Echo arguments.",
        parameters={
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
        },
        roles=ALL_ROLES,
        read_only=True,
        handler=handler,
    )


# --------------------------------------------------------------------------- #
# happy path / injection / session reuse
# --------------------------------------------------------------------------- #


def test_chat_happy_path_returns_exact_contract_and_runs_tool() -> None:
    seen: list[ToolContext] = []
    registry = ToolRegistry([echo_spec(seen)])
    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[
                    ToolCall(id="call_1", name="read_echo", arguments='{"x": 1}')
                ],
            ),
            text_turn("回声是 1。"),
        ]
    )
    app, backend, _ = make_app(llm=llm, registry=registry)

    with TestClient(app) as client:
        response = chat(
            client,
            message="测试回声",
            context={"view": "impl", "pipeline_id": "p1"},
        )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "session_id",
        "request_id",
        "reply",
        "cards",
        "pending_action",
        "trace",
        "usage",
    }
    assert body["session_id"].startswith("s_")
    assert body["request_id"].startswith("r_")
    assert body["reply"] == "回声是 1。"
    assert body["cards"] == [
        {"type": "echo", "title": "回声", "data": {"x": 1}}
    ]
    assert body["pending_action"] is None
    assert len(body["trace"]) == 1
    assert body["trace"][0]["tool"] == "read_echo"
    assert body["trace"][0]["status"] == "ok"
    assert isinstance(body["trace"][0]["ms"], int)
    assert body["usage"] == {"prompt_tokens": 10, "completion_tokens": 4}

    # The tool received the caller token and the per-request page context.
    ctx = seen[0]
    assert ctx.role == "dev"
    assert ctx.token == TOKEN_DEV
    assert ctx.session.context == {"view": "impl", "pipeline_id": "p1", "alert_uid": None}
    assert ctx.actions is app.state.actions
    assert ctx.actions is not None

    # Only the injected backend was used, and nothing was written.
    assert backend.writes == []
    assert {call["path"] for call in backend.calls} == {WHOAMI_PATH}
    assert llm.probe_calls == 1


def test_request_id_uses_the_proxy_header_when_present() -> None:
    llm = FakeLLM([text_turn("好的。")])
    app, _, _ = make_app(llm=llm)

    with TestClient(app) as client:
        response = chat(client, headers={"X-Request-Id": "req_1700000000_7"})

    assert response.status_code == 200
    assert response.json()["request_id"] == "req_1700000000_7"


def test_chat_reuses_the_session_and_llm_history() -> None:
    llm = FakeLLM([text_turn("第一次回答"), text_turn("第二次回答")])
    app, _, _ = make_app(llm=llm)

    with TestClient(app) as client:
        first = chat(client, message="第一问")
        assert first.status_code == 200
        session_id = first.json()["session_id"]

        second = chat(client, message="第二问", session_id=session_id)

    assert second.status_code == 200
    assert second.json()["session_id"] == session_id
    assert second.json()["reply"] == "第二次回答"
    messages = llm.calls[1]["messages"]
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert messages[1]["content"] == "第一问"
    assert messages[2]["content"] == "第一次回答"
    assert messages[3]["content"] == "第二问"


def test_opencode_go_routes_probe_and_conversations_separately() -> None:
    requests: list[httpx.Request] = []
    config = make_config(llm_base_url="https://opencode.ai/inference/go/openai/v1/")

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    app, _, _ = make_app(
        config=config,
        llm=lambda: LLMClient(config, transport=httpx.MockTransport(respond)),
    )
    with TestClient(app) as client:
        assert client.get("/agent/health").json()["tool_calling"] is True
        first = chat(client).json()["session_id"]
        other = chat(client).json()["session_id"]
        assert chat(client, session_id=first).json()["reply"] == "ok"

    probe, one, two, followup = [
        request.headers["x-opencode-session"] for request in requests
    ]
    assert one == followup
    assert len({probe, one, two}) == 3
    for request in requests:
        assert request.headers["user-agent"] == f"sevnce-ai-pipe-agent/{__version__}"
        routing_id = request.headers["x-opencode-session"]
        assert routing_id and routing_id not in (first, other, TOKEN_DEV, LLM_SECRET)


def test_create_app_injects_fake_dependencies_and_keeps_config_overrides() -> None:
    backend = FakeBackend()
    llm = FakeLLM([text_turn("ok")])
    sessions = SessionStore(ttl_s=60)
    registry = build_read_registry()
    actions = object()
    audit = object()
    concurrency = asyncio.Semaphore(CONCURRENCY_LIMIT)

    app = create_app(
        make_config(),
        backend=backend,
        llm=llm,
        sessions=sessions,
        registry=registry,
        actions=actions,
        audit=audit,
        concurrency=concurrency,
        enabled=False,
        llm_model="override-model",
    )

    assert app.state.backend is backend
    assert app.state.llm_factory() is llm
    assert app.state.sessions is sessions
    assert app.state.registry is registry
    assert app.state.actions is actions
    assert app.state.audit is audit
    assert app.state.concurrency is concurrency
    assert app.state.config.enabled is False
    assert app.state.config.llm_model == "override-model"


# --------------------------------------------------------------------------- #
# auth
# --------------------------------------------------------------------------- #


def test_no_auth_deployment_accepts_anonymous_dev() -> None:
    llm = FakeLLM([text_turn("匿名可用")])
    app, backend, _ = make_app(llm=llm, backend=FakeBackend({"": "dev"}))

    with TestClient(app) as client:
        missing = chat(client, token=None)
        empty_bearer = chat(
            client, token=None, headers={"Authorization": "Bearer "}
        )

    assert missing.status_code == 200
    assert missing.json()["reply"] == "匿名可用"
    assert empty_bearer.status_code == 200
    # The successful anonymous role is cached for 60s, so one whoami call
    # serves both requests; both were anonymous (empty token).
    assert [call["path"] for call in backend.calls] == [WHOAMI_PATH]
    assert backend.calls[0]["token"] == ""


def test_auth_enabled_deployment_rejects_anonymous_whoami_as_anon() -> None:
    llm = FakeLLM([text_turn("不应调用")])
    app, backend, _ = make_app(
        llm=llm, backend=FakeBackend({"": "anon"})
    )

    with TestClient(app) as client:
        response = chat(client, token=None)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
    assert [call["path"] for call in backend.calls] == [WHOAMI_PATH]
    assert llm.calls == []


@pytest.mark.parametrize(
    "authorization",
    ["Token abc", "Basic dXNlcjpwYXNz"],
)
def test_malformed_authorization_header_is_401(authorization: str) -> None:
    app, _, llm = make_app()

    with TestClient(app) as client:
        response = chat(client, token=None, headers={"Authorization": authorization})

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
    assert llm.calls == []


def test_invalid_token_is_401_and_never_calls_the_model() -> None:
    llm = FakeLLM([text_turn("不应调用")])
    app, backend, _ = make_app(llm=llm)

    with TestClient(app) as client:
        response = chat(client, token=TOKEN_BAD)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
    assert [call["path"] for call in backend.calls] == [WHOAMI_PATH]
    assert llm.calls == []


def test_anon_role_is_rejected() -> None:
    llm = FakeLLM([text_turn("不应调用")])
    app, _, _ = make_app(llm=llm, backend=FakeBackend({TOKEN_DEV: "anon"}))

    with TestClient(app) as client:
        response = chat(client)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
    assert llm.calls == []


def test_impl_role_is_allowed_and_sees_impl_tool_specs() -> None:
    registry = build_read_registry()
    llm = FakeLLM([text_turn("实施视角")])
    app, _, _ = make_app(
        llm=llm,
        registry=registry,
        backend=FakeBackend({TOKEN_IMPL: "impl"}),
    )

    with TestClient(app) as client:
        response = chat(client, token=TOKEN_IMPL, message="查看态势")

    assert response.status_code == 200
    assert response.json()["reply"] == "实施视角"
    assert llm.calls[0]["tools"] == registry.specs("impl")


def test_disabled_agent_returns_403_agent_disabled() -> None:
    llm = FakeLLM([text_turn("不应调用")])
    app, _, _ = make_app(llm=llm, enabled=False)

    with TestClient(app) as client:
        response = chat(client)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "agent_disabled"
    assert llm.calls == []


def test_chat_fails_closed_when_tool_calling_probe_is_false() -> None:
    llm = FakeLLM([text_turn("不应调用")], probe=False)
    app, _, _ = make_app(llm=llm)

    with TestClient(app) as client:
        response = chat(client)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "tool_calling_unsupported"
    assert set(response.json()) == {"error"}
    assert llm.calls == []


# --------------------------------------------------------------------------- #
# session id policy
# --------------------------------------------------------------------------- #


def test_unknown_session_id_is_403_and_does_not_create_a_session() -> None:
    llm = FakeLLM([text_turn("不应调用")])
    app, _, _ = make_app(llm=llm)

    with TestClient(app) as client:
        response = chat(client, session_id="s_does_not_exist")

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "invalid_session"
    assert llm.calls == []


def test_foreign_session_id_is_403_and_leaves_the_owner_session_untouched() -> None:
    llm = FakeLLM([text_turn("第一次回答")])
    app, _, _ = make_app(llm=llm)

    with TestClient(app) as client:
        first = chat(client, token=TOKEN_DEV, message="第一问")
        session_id = first.json()["session_id"]
        session = app.state.sessions.get(session_id, hash_token(TOKEN_DEV))
        assert session is not None
        before = list(session.messages)

        response = chat(
            client,
            token=TOKEN_OTHER,
            message="偷用会话",
            session_id=session_id,
        )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "invalid_session"
    assert session.messages == before
    assert len(llm.calls) == 1


def test_expired_session_id_is_403() -> None:
    class FakeClock:
        def __init__(self) -> None:
            self.now = 1_000.0

        def __call__(self) -> float:
            return self.now

        def advance(self, seconds: float) -> None:
            self.now += seconds

    clock = FakeClock()
    sessions = SessionStore(ttl_s=10, clock=clock)
    expired = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    clock.advance(11)

    llm = FakeLLM([text_turn("不应调用")])
    app, _, _ = make_app(llm=llm, sessions=sessions)

    with TestClient(app) as client:
        response = chat(client, session_id=expired.session_id)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "invalid_session"
    assert llm.calls == []


# --------------------------------------------------------------------------- #
# request validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("message", ["", "   ", "\n\t "])
def test_empty_message_is_400_invalid_request(message: str) -> None:
    llm = FakeLLM([text_turn("不应调用")])
    app, _, _ = make_app(llm=llm)

    with TestClient(app) as client:
        response = chat(client, message=message)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert llm.calls == []


def test_missing_context_is_400_invalid_request() -> None:
    app, _, llm = make_app()

    with TestClient(app) as client:
        response = client.post(
            "/agent/chat",
            json={"message": "你好"},
            headers={"Authorization": f"Bearer {TOKEN_DEV}"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert set(response.json()) == {"error"}
    assert llm.calls == []


def test_malformed_json_is_400_invalid_request() -> None:
    app, _, llm = make_app()

    with TestClient(app) as client:
        response = client.post(
            "/agent/chat",
            content="{not json",
            headers={
                "Authorization": f"Bearer {TOKEN_DEV}",
                "Content-Type": "application/json",
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert llm.calls == []


def test_message_longer_than_the_input_limit_is_400() -> None:
    app, _, llm = make_app()

    with TestClient(app) as client:
        response = chat(client, message="x" * 4001)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert llm.calls == []


# --------------------------------------------------------------------------- #
# rate limiting
# --------------------------------------------------------------------------- #


def test_rate_limit_is_twenty_per_minute_per_session() -> None:
    llm = FakeLLM([text_turn(f"回答 {index}") for index in range(RATE_LIMIT_MAX + 1)])
    app, _, _ = make_app(llm=llm)

    with TestClient(app) as client:
        first = chat(client, message="第 1 问")
        assert first.status_code == 200
        session_id = first.json()["session_id"]

        for index in range(2, RATE_LIMIT_MAX + 1):
            response = chat(client, message=f"第 {index} 问", session_id=session_id)
            assert response.status_code == 200, response.text

        limited = chat(client, message="第 21 问", session_id=session_id)

        # A different session has its own bucket even while this one is hot.
        fresh = chat(client, message="新会话")

    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "rate_limited"
    assert limited.headers.get("Retry-After") is not None
    assert fresh.status_code == 200
    assert len(llm.calls) == RATE_LIMIT_MAX + 1


def test_rate_limit_window_slides_after_a_minute() -> None:
    class FakeClock:
        def __init__(self) -> None:
            self.now = 1_000.0

        def __call__(self) -> float:
            return self.now

        def advance(self, seconds: float) -> None:
            self.now += seconds

    clock = FakeClock()
    limiter = SessionRateLimiter(limit=2, window_s=60.0, clock=clock)
    llm = FakeLLM([text_turn("一"), text_turn("二"), text_turn("三")])
    app, _, _ = make_app(llm=llm, rate_limiter=limiter)

    with TestClient(app) as client:
        first = chat(client, message="一")
        session_id = first.json()["session_id"]
        assert chat(client, message="二", session_id=session_id).status_code == 200

        blocked = chat(client, message="三", session_id=session_id)
        assert blocked.status_code == 429

        clock.advance(61)
        allowed = chat(client, message="四", session_id=session_id)

    assert allowed.status_code == 200
    assert allowed.json()["reply"] == "三"
    assert len(llm.calls) == 3


# --------------------------------------------------------------------------- #
# read-only action safety
# --------------------------------------------------------------------------- #


def test_default_registry_contains_only_read_tools() -> None:
    names = [spec.name for spec in READ_TOOLS]

    assert len(names) == len(set(names))
    assert all(spec.read_only for spec in READ_TOOLS)
    assert not any(name.startswith("request_") for name in names)

    for module in (
        system_tools,
        pipelines_tools,
        alerts_tools,
        evidence_tools,
        logs_tools,
        catalog_tools,
        report_tools,
    ):
        for spec in module.TOOLS:
            assert spec.name in names

    registry = build_read_registry()
    assert {
        spec["function"]["name"] for spec in registry.specs("dev")
    } == set(names)


def test_request_tool_creates_a_pending_action_and_never_executes_a_write() -> None:
    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_stop",
                        name="request_stop_pipeline",
                        arguments='{"pipeline_id": "p1"}',
                    )
                ],
            ),
        ]
    )
    app, backend, _ = make_app(llm=llm)

    with TestClient(app) as client:
        response = chat(client, message="停止 p1")

    assert response.status_code == 200
    body = response.json()
    assert body["pending_action"] is not None
    assert body["pending_action"]["tool"] == "stop_pipeline"
    assert body["pending_action"]["target"] == "p1"
    assert body["trace"][0]["tool"] == "request_stop_pipeline"
    assert body["trace"][0]["status"] == "ok"
    assert body["cards"][0]["type"] == "confirm"
    # Chat only created the pending action; no write endpoint was called.
    assert backend.writes == []


# --------------------------------------------------------------------------- #
# hard 45s budget
# --------------------------------------------------------------------------- #


class SlowLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def probe_tools(self) -> bool:
        return True

    async def chat(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.calls += 1
        await asyncio.sleep(5)
        return text_turn("太晚了")


def test_hard_deadline_returns_request_timeout_and_rolls_back_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.chat.CHAT_DEADLINE_S", 0.05)
    sessions = SessionStore(ttl_s=60)
    session = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    llm = SlowLLM()
    app, backend, _ = make_app(llm=llm, sessions=sessions)

    with TestClient(app) as client:
        started = time.monotonic()
        response = chat(client, session_id=session.session_id, message="慢请求")
        elapsed = time.monotonic() - started

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "request_timeout"
    assert set(response.json()) == {"error"}
    assert elapsed < 2
    assert llm.calls == 1
    assert backend.writes == []

    stored = sessions.get(session.session_id, hash_token(TOKEN_DEV))
    assert stored is not None
    assert stored.messages == []
    assert stored.context == {}


def test_timeout_on_an_action_tool_returns_no_pending_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.chat.CHAT_DEADLINE_S", 0.05)
    started: list[bool] = []

    async def slow_action(args: dict, ctx: ToolContext) -> ToolResult:
        started.append(True)
        await asyncio.sleep(5)
        return ToolResult(
            data={"status": "pending_confirmation"},
            pending_action={"action_id": "act_1", "tool": "stop_pipeline"},
        )

    registry = ToolRegistry(
        [
            ToolSpec(
                name="request_stop_pipeline",
                description="Request a stop.",
                parameters={"type": "object", "properties": {}},
                roles=ALL_ROLES,
                read_only=False,
                handler=slow_action,
            )
        ]
    )
    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_stop",
                        name="request_stop_pipeline",
                        arguments='{"pipeline_id": "p1"}',
                    )
                ],
            )
        ]
    )
    app, backend, _ = make_app(llm=llm, registry=registry)

    with TestClient(app) as client:
        response = chat(client, message="停止 p1")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "request_timeout"
    assert "pending_action" not in response.json()
    assert started == [True]
    assert backend.writes == []


# --------------------------------------------------------------------------- #
# per-session serialization / per-request usage
# --------------------------------------------------------------------------- #


class BlockingLLM:
    """Blocks every chat call until released; tracks overlap."""

    def __init__(self) -> None:
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.two_started = asyncio.Event()

    async def probe_tools(self) -> bool:
        return True

    async def chat(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.started.set()
        if self.active >= 2:
            self.two_started.set()
        await self.release.wait()
        self.active -= 1
        return text_turn(f"回答 {self.calls}")


def _chat_body(session_id: str, message: str = "并发") -> dict:
    return {
        "session_id": session_id,
        "message": message,
        "context": {"view": "impl"},
    }


async def test_same_session_turns_are_serialized() -> None:
    sessions = SessionStore(ttl_s=60)
    session = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    llm = BlockingLLM()
    app, _, _ = make_app(llm=llm, sessions=sessions)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent.test") as client:
        headers = {"Authorization": f"Bearer {TOKEN_DEV}"}
        first = asyncio.create_task(
            client.post("/agent/chat", json=_chat_body(session.session_id), headers=headers)
        )
        await asyncio.wait_for(llm.started.wait(), timeout=1)

        second = asyncio.create_task(
            client.post("/agent/chat", json=_chat_body(session.session_id), headers=headers)
        )
        await asyncio.sleep(0.05)
        assert llm.calls == 1
        assert llm.max_active == 1

        llm.release.set()
        responses = await asyncio.gather(first, second)

    assert [response.status_code for response in responses] == [200, 200]
    assert llm.calls == 2
    assert llm.max_active == 1


async def test_different_sessions_can_run_concurrently() -> None:
    sessions = SessionStore(ttl_s=60)
    first_session = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    second_session = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    llm = BlockingLLM()
    app, _, _ = make_app(llm=llm, sessions=sessions)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent.test") as client:
        headers = {"Authorization": f"Bearer {TOKEN_DEV}"}
        first = asyncio.create_task(
            client.post("/agent/chat", json=_chat_body(first_session.session_id), headers=headers)
        )
        second = asyncio.create_task(
            client.post("/agent/chat", json=_chat_body(second_session.session_id), headers=headers)
        )
        await asyncio.wait_for(llm.two_started.wait(), timeout=1)
        assert llm.max_active == 2

        llm.release.set()
        responses = await asyncio.gather(first, second)

    assert [response.status_code for response in responses] == [200, 200]
    assert llm.max_active == 2


# --------------------------------------------------------------------------- #
# app-wide concurrency cap
# --------------------------------------------------------------------------- #


class CapBlockingLLM:
    """Blocks turns until released and records the maximum overlap."""

    def __init__(self) -> None:
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.four_started = asyncio.Event()
        self.release = asyncio.Event()

    async def probe_tools(self) -> bool:
        return True

    async def chat(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        if self.active >= CONCURRENCY_LIMIT:
            self.four_started.set()
        await self.release.wait()
        self.active -= 1
        return text_turn(f"回答 {self.calls}")


async def test_global_concurrency_cap_runs_four_turns_and_queues_the_fifth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.chat.CHAT_DEADLINE_S", 5.0)
    sessions = SessionStore(ttl_s=60)
    session_ids = [
        sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev").session_id
        for _ in range(CONCURRENCY_LIMIT + 1)
    ]
    llm = CapBlockingLLM()
    app, _, _ = make_app(llm=llm, sessions=sessions)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent.test") as client:
        headers = {"Authorization": f"Bearer {TOKEN_DEV}"}
        requests = [
            asyncio.create_task(
                client.post(
                    "/agent/chat",
                    json=_chat_body(session_id),
                    headers=headers,
                )
            )
            for session_id in session_ids
        ]

        await asyncio.wait_for(llm.four_started.wait(), timeout=1)
        await asyncio.sleep(0.05)
        assert llm.calls == CONCURRENCY_LIMIT
        assert llm.max_active == CONCURRENCY_LIMIT

        llm.release.set()
        responses = await asyncio.gather(*requests)

    assert [response.status_code for response in responses] == [200] * (
        CONCURRENCY_LIMIT + 1
    )
    assert llm.calls == CONCURRENCY_LIMIT + 1
    assert llm.max_active == CONCURRENCY_LIMIT


async def test_global_concurrency_429_when_no_slot_within_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.chat.CHAT_DEADLINE_S", 0.1)
    sessions = SessionStore(ttl_s=60)
    session = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
    for _ in range(CONCURRENCY_LIMIT):
        await semaphore.acquire()

    llm = FakeLLM([text_turn("允许执行")])
    app, _, _ = make_app(
        llm=llm, sessions=sessions, concurrency=semaphore
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent.test") as client:
        headers = {"Authorization": f"Bearer {TOKEN_DEV}"}
        started = time.monotonic()
        blocked = await client.post(
            "/agent/chat",
            json=_chat_body(session.session_id),
            headers=headers,
        )
        elapsed = time.monotonic() - started

        assert blocked.status_code == 429
        assert blocked.json()["error"]["code"] == "concurrency_limited"
        assert blocked.headers.get("Retry-After") is not None
        assert 0.05 <= elapsed < 1.0
        assert llm.calls == []

        # Releasing a slot must let the next request through (gate not stuck).
        semaphore.release()
        allowed = await client.post(
            "/agent/chat",
            json=_chat_body(session.session_id),
            headers=headers,
        )

    assert allowed.status_code == 200
    assert allowed.json()["reply"] == "允许执行"
    assert len(llm.calls) == 1


class FlakyLLMFactory:
    """Raises on the first route call, then returns a scripted LLM."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.calls = 0

    def __call__(self) -> Any:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("factory exploded")
        return self.llm


async def test_global_concurrency_slot_released_after_factory_error() -> None:
    sessions = SessionStore(ttl_s=60)
    session = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    fake = FakeLLM([text_turn("第二次成功")])
    factory = FlakyLLMFactory(fake)
    semaphore = asyncio.Semaphore(1)
    app, _, _ = make_app(
        llm=factory, sessions=sessions, concurrency=semaphore
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent.test") as client:
        headers = {"Authorization": f"Bearer {TOKEN_DEV}"}
        first = await client.post(
            "/agent/chat",
            json=_chat_body(session.session_id),
            headers=headers,
        )
        second = await client.post(
            "/agent/chat",
            json=_chat_body(session.session_id),
            headers=headers,
        )

    assert first.status_code == 503
    assert first.json()["error"]["code"] == "model_error"
    assert factory.calls == 2
    assert second.status_code == 200
    assert second.json()["reply"] == "第二次成功"


class SlowOnceLLM:
    """The first chat turn blocks; later turns answer immediately."""

    def __init__(self) -> None:
        self.calls = 0

    async def probe_tools(self) -> bool:
        return True

    async def chat(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.calls += 1
        if self.calls == 1:
            await asyncio.sleep(5)
        return text_turn(f"回答 {self.calls}")


def test_global_concurrency_slot_released_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.chat.CHAT_DEADLINE_S", 0.1)
    sessions = SessionStore(ttl_s=60)
    session = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    llm = SlowOnceLLM()
    semaphore = asyncio.Semaphore(1)
    app, _, _ = make_app(
        llm=llm, sessions=sessions, concurrency=semaphore
    )

    with TestClient(app) as client:
        first = chat(client, session_id=session.session_id, message="超时")
        second = chat(client, session_id=session.session_id, message="重试")

    assert first.status_code == 503
    assert first.json()["error"]["code"] == "request_timeout"
    assert second.status_code == 200
    assert second.json()["reply"] == "回答 2"
    assert llm.calls == 2


class CancellableLLM:
    """The first chat turn blocks until cancelled; later turns answer at once."""

    def __init__(self) -> None:
        self.calls = 0
        self.started = asyncio.Event()

    async def probe_tools(self) -> bool:
        return True

    async def chat(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            await asyncio.sleep(5)
        return text_turn(f"回答 {self.calls}")


async def test_global_concurrency_slot_released_on_cancellation() -> None:
    sessions = SessionStore(ttl_s=60)
    session = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    llm = CancellableLLM()
    semaphore = asyncio.Semaphore(1)
    app, _, _ = make_app(
        llm=llm, sessions=sessions, concurrency=semaphore
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent.test") as client:
        headers = {"Authorization": f"Bearer {TOKEN_DEV}"}
        task = asyncio.create_task(
            client.post(
                "/agent/chat",
                json=_chat_body(session.session_id),
                headers=headers,
            )
        )
        await asyncio.wait_for(llm.started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        second = await client.post(
            "/agent/chat",
            json=_chat_body(session.session_id),
            headers=headers,
        )

    assert second.status_code == 200
    assert second.json()["reply"] == "回答 2"


class SharedUsageLLM:
    """Every call writes a bogus shared ``last_usage`` but a correct per-turn one."""

    def __init__(self) -> None:
        self.calls = 0

    async def probe_tools(self) -> bool:
        return True

    async def chat(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.calls += 1
        marker = next(
            message["content"]
            for message in reversed(messages)
            if message.get("role") == "user"
        )
        turn = text_turn(f"回答 {marker}")
        # Shared-client field: would be wrong under concurrency if the loop
        # trusted it instead of the per-call usage channel.
        self.last_usage = {"prompt_tokens": 999, "completion_tokens": 999}
        await asyncio.sleep(0)
        turn.usage = {
            "prompt_tokens": 1 if marker == "A" else 2,
            "completion_tokens": 0,
        }
        return turn


async def test_usage_is_attributed_per_request_not_by_shared_last_usage() -> None:
    sessions = SessionStore(ttl_s=60)
    session_a = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    session_b = sessions.get_or_create(None, hash_token(TOKEN_DEV), "dev")
    app, _, _ = make_app(llm=SharedUsageLLM(), sessions=sessions)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent.test") as client:
        headers = {"Authorization": f"Bearer {TOKEN_DEV}"}
        first, second = await asyncio.gather(
            client.post(
                "/agent/chat",
                json=_chat_body(session_a.session_id, "A"),
                headers=headers,
            ),
            client.post(
                "/agent/chat",
                json=_chat_body(session_b.session_id, "B"),
                headers=headers,
            ),
        )

    assert first.status_code == 200
    assert second.status_code == 200
    usage_by_reply = {
        first.json()["reply"]: first.json()["usage"],
        second.json()["reply"]: second.json()["usage"],
    }
    assert usage_by_reply["回答 A"]["prompt_tokens"] == 1
    assert usage_by_reply["回答 B"]["prompt_tokens"] == 2
    assert all(
        usage["prompt_tokens"] != 999 for usage in usage_by_reply.values()
    )


def test_chat_deadline_constant_matches_the_loop_budget() -> None:
    from agent.loop import LOOP_TIMEOUT_S

    assert CHAT_DEADLINE_S == LOOP_TIMEOUT_S == 45.0
