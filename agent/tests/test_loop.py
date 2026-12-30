"""Tests for the OpenAI-compatible LLM client and the tool-calling loop.

Everything here is offline: the LLM is either a scripted fake or an
``httpx.MockTransport``; tools come from a fake registry or tiny in-test specs.
"""

from __future__ import annotations

import inspect
import json

import httpx
import pytest

from agent.auth import hash_token
from agent.backend import BackendClient
from agent.config import AgentConfig
from agent.llm import AssistantTurn, LLMClient, LLMError, ToolCall
from agent.loop import AgentLoop
from agent.sessions import Session
from agent.tools.base import (
    ToolContext,
    ToolDenied,
    ToolNotFound,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)

LLM_BASE = "http://llm.test/v1"
LLM_SECRET = "sk-test-SECRET-0123456789"
TOKEN = "tok-user-SECRET-9876543210"


def make_config(**overrides: object) -> AgentConfig:
    values: dict[str, object] = {
        "backend_url": "http://backend.test:8080",
        "llm_base_url": LLM_BASE,
        "llm_api_key": LLM_SECRET,
        "llm_model": "tool-model",
        "max_tokens": 321,
        "llm_timeout_s": 12.5,
    }
    values.update(overrides)
    return AgentConfig(**values)  # type: ignore[arg-type]


def make_session(role: str = "dev") -> Session:
    return Session(
        session_id="s_test",
        token_hash=hash_token(TOKEN),
        role=role,  # type: ignore[arg-type]
        messages=[],
        context={},
        created_at=0.0,
        last_used=0.0,
    )


class FakeLLM:
    """Scripted LLM. Each item is an AssistantTurn, an exception, or a callable."""

    def __init__(self, turns: list, usage: dict | None = None) -> None:
        self._turns = list(turns)
        self._usage = usage if usage is not None else {"prompt_tokens": 5, "completion_tokens": 2}
        self.calls: list[dict] = []
        self.last_usage: dict = {}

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
            return turn(messages, tools)
        self.last_usage = dict(self._usage)
        return turn


class FakeRegistry:
    """Minimal registry whose handlers are supplied per test."""

    def __init__(self, handlers: dict | None = None, names: tuple[str, ...] = ("read_echo",)) -> None:
        self.handlers = handlers or {}
        self._names = names
        self.roles_seen: list[str] = []
        self.executed: list[tuple[str, dict, ToolContext]] = []

    def specs(self, role: str) -> list[dict]:
        self.roles_seen.append(role)
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"test tool {name}",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for name in self._names
        ]

    def get(self, name: str) -> ToolSpec | None:
        return None

    async def execute(self, name: str, args: dict, ctx: ToolContext) -> ToolResult:
        self.executed.append((name, args, ctx))
        handler = self.handlers.get(name)
        if handler is None:
            raise ToolNotFound(name)
        result = handler(args, ctx)
        if inspect.isawaitable(result):
            result = await result
        return result


async def test_degraded_tool_caveat_is_appended_to_the_final_reply() -> None:
    def degraded(args: dict, ctx: ToolContext) -> ToolResult:
        return ToolResult(
            data={
                "models_endpoint_unavailable": True,
                "reply_caveat": "模型目录接口不可用，算法/规则可用性未知。",
            }
        )

    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_1", name="read_degraded", arguments="{}"
                    )
                ],
            ),
            AssistantTurn(content="所有算法都可用。", tool_calls=[]),
        ]
    )
    registry = FakeRegistry({"read_degraded": degraded}, names=("read_degraded",))
    loop = AgentLoop(llm, registry, make_config())

    result = await loop.run(make_session(), "算法可用吗", {"view": "impl"}, TOKEN)

    assert result.reply.startswith("所有算法都可用。")
    assert result.reply.endswith("模型目录接口不可用，算法/规则可用性未知。")

    # A caveat already present in the model text is not duplicated.
    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_1", name="read_degraded", arguments="{}"
                    )
                ],
            ),
            AssistantTurn(
                content="模型目录接口不可用，算法/规则可用性未知。",
                tool_calls=[],
            ),
        ]
    )
    loop = AgentLoop(llm, registry, make_config())
    result = await loop.run(make_session(), "算法可用吗", {"view": "impl"}, TOKEN)
    assert result.reply.count("模型目录接口不可用") == 1


async def test_tool_call_then_final_reply_executes_once_and_traces() -> None:
    captured: dict = {}

    def read_echo(args: dict, ctx: ToolContext) -> ToolResult:
        captured["ctx"] = ctx
        return ToolResult(
            data={"echo": args["x"]},
            card={"type": "echo", "title": "回声", "data": args},
        )

    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[
                    ToolCall(id="call_1", name="read_echo", arguments='{"x": 1}')
                ],
            ),
            AssistantTurn(content="回声是 1。", tool_calls=[]),
        ]
    )
    registry = FakeRegistry({"read_echo": read_echo})
    config = make_config()
    loop = AgentLoop(llm, registry, config)
    session = make_session()

    result = await loop.run(session, "测试回声", {"view": "impl"}, TOKEN)

    assert [item[0] for item in registry.executed] == ["read_echo"]
    assert registry.executed[0][1] == {"x": 1}
    assert registry.roles_seen == ["dev"]
    assert result.reply == "回声是 1。"
    assert result.cards == [
        {"type": "echo", "title": "回声", "data": {"x": 1}}
    ]
    assert result.pending_action is None
    assert len(result.trace) == 1
    assert result.trace[0]["tool"] == "read_echo"
    assert result.trace[0]["status"] == "ok"
    assert isinstance(result.trace[0]["ms"], int)
    assert result.usage == {"prompt_tokens": 10, "completion_tokens": 4}

    # Two model turns: the tool call, then the final answer.
    assert len(llm.calls) == 2
    first_call = llm.calls[0]
    assert first_call["tools"] == registry.specs("dev")
    first_messages = first_call["messages"]
    assert first_messages[0]["role"] == "system"
    assert "确认" in first_messages[0]["content"]
    assert first_messages[1] == {"role": "user", "content": "测试回声"}

    second_messages = llm.calls[1]["messages"]
    tool_messages = [m for m in second_messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_1"
    assert json.loads(tool_messages[0]["content"]) == {
        "tool": "read_echo",
        "data": {"echo": 1},
    }
    assistant_with_calls = [
        m for m in second_messages if m.get("role") == "assistant" and m.get("tool_calls")
    ]
    assert assistant_with_calls[0]["tool_calls"][0] == {
        "id": "call_1",
        "type": "function",
        "function": {"name": "read_echo", "arguments": '{"x": 1}'},
    }

    # ToolContext carries the session, role, user token, backend and config.
    ctx = captured["ctx"]
    assert isinstance(ctx, ToolContext)
    assert ctx.session is session
    assert ctx.role == "dev"
    assert ctx.token == TOKEN
    assert isinstance(ctx.backend, BackendClient)
    assert ctx.config is config
    assert ctx.actions is None

    # History is persisted without the per-request system prompt.
    assert [m["role"] for m in session.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert session.messages[-1]["content"] == "回声是 1。"
    assert session.context == {"view": "impl"}


async def test_pending_action_stops_loop_immediately() -> None:
    pending = {
        "action_id": "act_1",
        "tool": "stop_pipeline",
        "target": "p1",
        "title": "停止管线 p1",
        "expires_at": 1796697000000,
    }
    confirm_card = {"type": "confirm", "title": "确认停止", "data": pending}

    def request_stop(args: dict, ctx: ToolContext) -> ToolResult:
        assert args == {"pipeline_id": "p1"}
        return ToolResult(
            data={"status": "pending_confirmation"},
            card=confirm_card,
            pending_action=pending,
        )

    llm = FakeLLM(
        [
            AssistantTurn(
                content="准备停止 p1。",
                tool_calls=[
                    ToolCall(
                        id="call_stop",
                        name="request_stop_pipeline",
                        arguments='{"pipeline_id": "p1"}',
                    )
                ],
            ),
            # Must never be consumed.
            AssistantTurn(content="不应出现的第二轮", tool_calls=[]),
        ]
    )
    registry = FakeRegistry(
        {"request_stop_pipeline": request_stop}, names=("request_stop_pipeline",)
    )
    loop = AgentLoop(llm, registry, make_config())
    session = make_session()

    result = await loop.run(session, "停止 p1", {"view": "impl"}, TOKEN)

    assert result.pending_action == pending
    assert result.cards == [confirm_card]
    assert result.reply == "准备停止 p1。"
    assert len(llm.calls) == 1
    assert len(registry.executed) == 1
    assert len(result.trace) == 1
    assert result.trace[0]["tool"] == "request_stop_pipeline"
    assert result.trace[0]["status"] == "ok"
    assert isinstance(result.trace[0]["ms"], int)
    assert [m["role"] for m in session.messages] == ["user", "assistant", "tool"]


async def test_pending_action_in_batch_skips_remaining_calls_and_keeps_history_valid() -> None:
    def request_stop(args: dict, ctx: ToolContext) -> ToolResult:
        return ToolResult(
            data={"status": "pending_confirmation"},
            card={"type": "confirm", "title": "确认停止", "data": {}},
            pending_action={"action_id": "act_2", "tool": "stop_pipeline"},
        )

    llm = FakeLLM(
        [
            AssistantTurn(
                content="准备停止。",
                tool_calls=[
                    ToolCall(
                        id="call_stop",
                        name="request_stop_pipeline",
                        arguments='{"pipeline_id": "p1"}',
                    ),
                    ToolCall(id="call_echo", name="read_echo", arguments="{}"),
                ],
            )
        ]
    )
    registry = FakeRegistry(
        {
            "request_stop_pipeline": request_stop,
            "read_echo": lambda args, ctx: ToolResult(data={"unexpected": True}),
        },
        names=("request_stop_pipeline", "read_echo"),
    )
    session = make_session()
    loop = AgentLoop(llm, registry, make_config())

    result = await loop.run(session, "停止并检查", {}, TOKEN)

    assert result.pending_action == {"action_id": "act_2", "tool": "stop_pipeline"}
    assert [item[0] for item in registry.executed] == ["request_stop_pipeline"]
    called_ids = [
        call["id"]
        for message in session.messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls", [])
    ]
    answered_ids = [
        message["tool_call_id"]
        for message in session.messages
        if message.get("role") == "tool"
    ]
    assert called_ids == answered_ids == ["call_stop", "call_echo"]


async def test_unknown_tool_returns_error_result_and_continues() -> None:
    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[
                    ToolCall(id="call_x", name="delete_everything", arguments="{}")
                ],
            ),
            AssistantTurn(content="该工具不可用，请换个问法。", tool_calls=[]),
        ]
    )
    registry = FakeRegistry({})
    loop = AgentLoop(llm, registry, make_config())

    result = await loop.run(make_session(), "乱调工具", {}, TOKEN)

    assert result.reply == "该工具不可用，请换个问法。"
    assert len(llm.calls) == 2
    assert len(result.trace) == 1
    assert result.trace[0]["status"] == "error"
    tool_message = next(
        m for m in llm.calls[1]["messages"] if m.get("role") == "tool"
    )
    payload = json.loads(tool_message["content"])
    assert payload["tool"] == "delete_everything"
    assert "未知工具" in payload["data"]["error"]


async def test_denied_tool_returns_error_result_and_continues() -> None:
    def denied(args: dict, ctx: ToolContext) -> ToolResult:
        raise ToolDenied("get_logs")

    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[ToolCall(id="call_logs", name="get_logs", arguments="{}")],
            ),
            AssistantTurn(content="当前角色不能全局查日志。", tool_calls=[]),
        ]
    )
    registry = FakeRegistry({"get_logs": denied}, names=("get_logs",))
    loop = AgentLoop(llm, registry, make_config())

    result = await loop.run(make_session(role="impl"), "查全部日志", {}, TOKEN)

    assert result.reply == "当前角色不能全局查日志。"
    tool_message = next(
        m for m in llm.calls[1]["messages"] if m.get("role") == "tool"
    )
    payload = json.loads(tool_message["content"])
    assert payload["tool"] == "get_logs"
    assert "无权" in payload["data"]["error"]


async def test_malformed_tool_arguments_return_error_and_continue() -> None:
    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[
                    ToolCall(id="call_bad", name="read_echo", arguments="{not json")
                ],
            ),
            AssistantTurn(content="参数有问题，请重试。", tool_calls=[]),
        ]
    )
    registry = FakeRegistry({})
    loop = AgentLoop(llm, registry, make_config())

    result = await loop.run(make_session(), "坏参数", {}, TOKEN)

    assert result.reply == "参数有问题，请重试。"
    assert registry.executed == []
    assert result.trace[0]["status"] == "error"
    tool_message = next(
        m for m in llm.calls[1]["messages"] if m.get("role") == "tool"
    )
    assert "参数" in json.loads(tool_message["content"])["data"]["error"]


async def test_max_tool_calls_exceeded_returns_apology() -> None:
    turns = [
        AssistantTurn(
            content=None,
            tool_calls=[
                ToolCall(id=f"call_{index}", name="read_echo", arguments="{}")
            ],
        )
        for index in range(5)
    ]
    llm = FakeLLM(turns)
    registry = FakeRegistry(
        {"read_echo": lambda args, ctx: ToolResult(data={"ok": True})}
    )
    loop = AgentLoop(llm, registry, make_config(max_tool_calls=2))
    session = make_session()

    result = await loop.run(session, "循环", {}, TOKEN)

    assert "无法在限定步骤内完成" in result.reply
    assert len(registry.executed) == 2
    assert len(llm.calls) == 3  # third turn proposed the over-limit call
    # Every persisted assistant tool_call must have a matching tool message so
    # the stored history stays valid for the next request.
    called_ids = [
        call["id"]
        for message in session.messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls", [])
    ]
    answered_ids = [
        message["tool_call_id"]
        for message in session.messages
        if message.get("role") == "tool"
    ]
    assert called_ids == answered_ids
    assert len(called_ids) == 3


async def test_max_model_turns_exceeded_returns_apology() -> None:
    turns = [
        AssistantTurn(
            content=None,
            tool_calls=[ToolCall(id=f"call_{i}", name="read_echo", arguments="{}")],
        )
        for i in range(6)
    ]
    llm = FakeLLM(turns)
    registry = FakeRegistry(
        {"read_echo": lambda args, ctx: ToolResult(data={"ok": True})}
    )
    loop = AgentLoop(llm, registry, make_config(max_model_turns=2))

    result = await loop.run(make_session(), "轮次", {}, TOKEN)

    assert "无法在限定步骤内完成" in result.reply
    assert len(registry.executed) == 2
    assert len(llm.calls) == 2


async def test_tool_errors_stop_after_two_retries() -> None:
    def boom(args: dict, ctx: ToolContext) -> ToolResult:
        raise RuntimeError("backend down with sk-SECRET")

    turns = [
        AssistantTurn(
            content=None,
            tool_calls=[ToolCall(id=f"call_{i}", name="read_echo", arguments="{}")],
        )
        for i in range(6)
    ]
    llm = FakeLLM(turns)
    registry = FakeRegistry({"read_echo": boom})
    loop = AgentLoop(llm, registry, make_config())

    result = await loop.run(make_session(), "一直失败", {}, TOKEN)

    assert len(registry.executed) == 3  # first attempt + 2 retries
    assert len(result.trace) == 3
    assert all(item["status"] == "error" for item in result.trace)
    assert "失败" in result.reply
    assert "sk-SECRET" not in result.reply
    assert len(llm.calls) == 3


@pytest.mark.parametrize(
    "error",
    [
        LLMError("timeout", "LLM request timed out after 60s"),
        LLMError("http_502", "bad gateway"),
        httpx.ReadTimeout("llm timed out"),
    ],
)
async def test_llm_errors_become_friendly_reply_and_never_crash(error: Exception) -> None:
    llm = FakeLLM([error])
    registry = FakeRegistry({})
    loop = AgentLoop(llm, registry, make_config())
    session = make_session()

    result = await loop.run(session, "你好", {}, TOKEN)

    assert "稍后重试" in result.reply
    assert result.pending_action is None
    assert result.cards == []
    assert result.trace == []
    assert session.messages[0] == {"role": "user", "content": "你好"}
    assert session.messages[-1] == {"role": "assistant", "content": result.reply}


async def test_45s_deadline_returns_apology_before_calling_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([0.0, 50.0, 50.0, 50.0])
    monkeypatch.setattr("agent.loop._now", lambda: next(ticks))
    llm = FakeLLM([AssistantTurn(content="不应调用", tool_calls=[])])
    loop = AgentLoop(llm, FakeRegistry({}), make_config())

    result = await loop.run(make_session(), "超时", {}, TOKEN)

    assert "无法在限定步骤内完成" in result.reply
    assert llm.calls == []


async def test_45s_deadline_after_slow_llm_skips_tool_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([0.0, 0.0, 50.0, 50.0])
    monkeypatch.setattr("agent.loop._now", lambda: next(ticks))
    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[ToolCall(id="c1", name="read_echo", arguments="{}")],
            )
        ]
    )
    registry = FakeRegistry({})
    session = make_session()
    loop = AgentLoop(llm, registry, make_config())

    result = await loop.run(session, "慢模型", {}, TOKEN)

    assert "无法在限定步骤内完成" in result.reply
    assert registry.executed == []
    assert len(llm.calls) == 1
    assert [m["role"] for m in session.messages] == ["user", "assistant"]


async def test_usage_accumulates_across_turns() -> None:
    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[ToolCall(id="c1", name="read_echo", arguments="{}")],
            ),
            AssistantTurn(content="完成", tool_calls=[]),
        ],
        usage={"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    )
    registry = FakeRegistry(
        {"read_echo": lambda args, ctx: ToolResult(data={"ok": True})}
    )
    loop = AgentLoop(llm, registry, make_config())

    result = await loop.run(make_session(), "用量", {}, TOKEN)

    assert result.usage == {
        "prompt_tokens": 14,
        "completion_tokens": 6,
        "total_tokens": 20,
    }


# ---------------------------------------------------------------------------
# ToolRegistry / ToolSpec
# ---------------------------------------------------------------------------


async def test_tool_registry_filters_specs_by_role_and_executes() -> None:
    seen: list[dict] = []

    async def handler(args: dict, ctx: ToolContext) -> ToolResult:
        seen.append(args)
        return ToolResult(data={"value": args["x"]})

    spec = ToolSpec(
        name="read_echo",
        description="Echo a value.",
        parameters={
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["x"],
        },
        roles=frozenset({"dev"}),
        read_only=True,
        handler=handler,
    )
    registry = ToolRegistry([spec])

    assert registry.specs("dev") == [
        {
            "type": "function",
            "function": {
                "name": "read_echo",
                "description": "Echo a value.",
                "parameters": spec.parameters,
            },
        }
    ]
    assert registry.specs("impl") == []
    assert registry.get("read_echo") is spec
    assert registry.get("missing") is None

    ctx = ToolContext(
        session=make_session(),
        role="dev",
        token=TOKEN,
        backend=BackendClient("http://backend.test"),
        config=make_config(),
    )
    result = await registry.execute("read_echo", {"x": "1"}, ctx)
    assert result.data == {"value": "1"}
    assert seen == [{"x": "1"}]

    with pytest.raises(ToolDenied):
        await registry.execute(
            "read_echo",
            {"x": "1"},
            ToolContext(
                session=make_session(role="impl"),
                role="impl",
                token=TOKEN,
                backend=ctx.backend,
                config=ctx.config,
            ),
        )
    with pytest.raises(ToolNotFound):
        await registry.execute("missing", {}, ctx)


def test_tool_registry_rejects_duplicate_names() -> None:
    spec = ToolSpec(
        name="read_echo",
        description="Echo.",
        parameters={"type": "object", "properties": {}},
        roles=frozenset({"dev", "impl"}),
        read_only=True,
        handler=lambda args, ctx: ToolResult(data={}),  # type: ignore[arg-type,return-value]
    )
    with pytest.raises(ValueError):
        ToolRegistry([spec, spec])


# ---------------------------------------------------------------------------
# LLMClient
# ---------------------------------------------------------------------------


def llm_client(handler, config: AgentConfig | None = None) -> LLMClient:
    return LLMClient(
        config or make_config(),
        transport=httpx.MockTransport(handler),
    )


async def test_chat_posts_openai_compatible_request_and_parses_response() -> None:
    seen: dict = {}
    tool_schema = [
        {
            "type": "function",
            "function": {
                "name": "read_echo",
                "description": "Echo.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert "x-opencode-session" not in request.headers
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["timeout"] = request.extensions.get("timeout")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_9",
                                    "type": "function",
                                    "function": {
                                        "name": "read_echo",
                                        "arguments": '{"x": 1}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 3,
                    "total_tokens": 14,
                },
            },
        )

    client = llm_client(handler)
    turn = await client.chat(
        [{"role": "user", "content": "hi"}], tool_schema
    )

    assert seen["method"] == "POST"
    assert seen["url"] == f"{LLM_BASE}/chat/completions"
    assert seen["auth"] == f"Bearer {LLM_SECRET}"
    assert seen["timeout"]["read"] == 12.5
    assert seen["body"]["model"] == "tool-model"
    assert seen["body"]["messages"] == [{"role": "user", "content": "hi"}]
    assert seen["body"]["tools"] == tool_schema
    assert seen["body"]["tool_choice"] == "auto"
    assert seen["body"]["temperature"] == 0.2
    assert seen["body"]["max_tokens"] == 321

    assert turn.content is None
    assert turn.tool_calls == [
        ToolCall(id="call_9", name="read_echo", arguments='{"x": 1}')
    ]
    assert client.last_usage == {
        "prompt_tokens": 11,
        "completion_tokens": 3,
        "total_tokens": 14,
    }
    # Usage also travels with the turn so concurrent requests do not need to
    # share ``LLMClient.last_usage``.
    assert turn.usage == {
        "prompt_tokens": 11,
        "completion_tokens": 3,
        "total_tokens": 14,
    }


async def test_chat_keeps_plain_content_and_empty_tool_calls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "你好"}}]},
        )

    client = llm_client(handler)
    turn = await client.chat([{"role": "user", "content": "hi"}], [])

    assert turn.content == "你好"
    assert turn.tool_calls == []
    assert client.last_usage == {}


async def test_chat_http_error_raises_llm_error_without_leaking_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"gateway failed for key {LLM_SECRET}")

    client = llm_client(handler)

    with pytest.raises(LLMError) as caught:
        await client.chat([{"role": "user", "content": "hi"}], [])

    exc = caught.value
    assert exc.code == "http_500"
    assert exc.status == 500
    assert "HTTP 500" in str(exc)
    assert LLM_SECRET not in str(exc)
    assert LLM_SECRET not in repr(exc)


async def test_chat_timeout_maps_to_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    client = llm_client(handler)

    with pytest.raises(LLMError) as caught:
        await client.chat([{"role": "user", "content": "hi"}], [])

    assert caught.value.code == "timeout"
    assert "timed out" in str(caught.value)


async def test_chat_connection_error_maps_to_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = llm_client(handler)

    with pytest.raises(LLMError) as caught:
        await client.chat([{"role": "user", "content": "hi"}], [])

    assert caught.value.code == "llm_unreachable"


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": []},
        {"choices": "not-a-list"},
        {"choices": [{"message": "not-a-dict"}]},
        {"choices": [{"message": {"content": "hi", "tool_calls": "nope"}}]},
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [{"id": "c1", "function": {}}],
                    }
                }
            ]
        },
    ],
)
async def test_chat_malformed_response_raises_llm_error(payload: dict) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    client = llm_client(handler)

    with pytest.raises(LLMError) as caught:
        await client.chat([{"role": "user", "content": "hi"}], [])

    assert caught.value.code == "bad_response"


async def test_chat_invalid_json_raises_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    client = llm_client(handler)

    with pytest.raises(LLMError) as caught:
        await client.chat([{"role": "user", "content": "hi"}], [])

    assert caught.value.code == "bad_json"


async def test_chat_unconfigured_raises_llm_error() -> None:
    client = llm_client(
        lambda request: httpx.Response(200, json={}),
        make_config(llm_api_key=""),
    )

    with pytest.raises(LLMError) as caught:
        await client.chat([{"role": "user", "content": "hi"}], [])

    assert caught.value.code == "llm_unconfigured"


async def test_probe_tools_sends_tiny_schema_and_returns_true() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}]}
        )

    client = llm_client(handler)

    assert await client.probe_tools() is True
    body = seen["body"]
    assert len(body["tools"]) == 1
    probe = body["tools"][0]
    assert probe["type"] == "function"
    assert probe["function"]["name"] == "ping"
    assert probe["function"]["parameters"]["type"] == "object"
    assert body["tool_choice"] == "auto"
    assert body["max_tokens"] <= 64


async def test_probe_tools_returns_false_on_http_error() -> None:
    client = llm_client(
        lambda request: httpx.Response(400, text="tools unsupported")
    )

    assert await client.probe_tools() is False


async def test_probe_tools_returns_false_on_malformed_response() -> None:
    client = llm_client(lambda request: httpx.Response(200, json={}))

    assert await client.probe_tools() is False


async def test_probe_tools_returns_false_when_unconfigured() -> None:
    client = llm_client(
        lambda request: httpx.Response(200, json={}),
        make_config(llm_base_url=""),
    )

    assert await client.probe_tools() is False


@pytest.mark.asyncio
async def test_session_history_keeps_whole_bounded_turns() -> None:
    llm = FakeLLM([AssistantTurn(content="done") for _ in range(50)])
    loop = AgentLoop(llm, FakeRegistry({}), make_config())
    session = make_session()
    for i in range(50):
        await loop.run(session, str(i), {}, TOKEN)
    assert len(session.messages) == 24
    assert session.messages[0] == {"role": "user", "content": "38"}
    session.messages[-3]["content"] = "大" * 50000
    assert loop._recent_history(session.messages) == session.messages[-2:]
