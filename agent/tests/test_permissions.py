"""Role permission tests for tool visibility and execution.

Hard rule: the model only sees tools registered for the current role, and even
if it invents a hidden tool name the registry refuses to execute it. These tests
are offline: fake LLM, in-test tools, no backend or network.
"""

from __future__ import annotations

import json

import pytest

from agent.auth import hash_token
from agent.backend import BackendClient
from agent.config import AgentConfig
from agent.llm import AssistantTurn, ToolCall
from agent.loop import AgentLoop
from agent.prompts import build_system_prompt
from agent.sessions import Session
from agent.tools.base import (
    ToolContext,
    ToolDenied,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)

TOKEN = "tok-permissions-SECRET-0123456789"
NOW = "2026-12-08T12:00:00+08:00"
TZ = "Asia/Shanghai"


def _listed_tools(prompt: str) -> list[str]:
    marker = "建议列表之外的工具："
    start = prompt.index(marker) + len(marker)
    end = prompt.index("。", start)
    return [part for part in prompt[start:end].split("、") if part]


def make_config() -> AgentConfig:
    return AgentConfig(
        backend_url="http://backend.test:8080",
        llm_base_url="http://llm.test/v1",
        llm_api_key="sk-permissions-SECRET-0123456789",
        llm_model="tool-model",
    )


def make_session(role: str = "dev") -> Session:
    return Session(
        session_id="s_permissions",
        token_hash=hash_token(TOKEN),
        role=role,  # type: ignore[arg-type]
        messages=[],
        context={},
        created_at=0.0,
        last_used=0.0,
    )


class FakeLLM:
    """Scripted LLM that records the messages/tools sent to it."""

    def __init__(self, turns: list[AssistantTurn]) -> None:
        self._turns = list(turns)
        self.calls: list[dict] = []

    async def chat(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "tools": tools,
            }
        )
        if not self._turns:
            raise AssertionError("FakeLLM received an unexpected extra chat call")
        return self._turns.pop(0)


def _spec(
    name: str,
    roles: frozenset[str],
    executed: list[tuple[str, dict]],
    *,
    data: dict | None = None,
) -> ToolSpec:
    async def handler(args: dict, ctx: ToolContext) -> ToolResult:
        executed.append((name, args))
        return ToolResult(data=data or {"ok": True})

    return ToolSpec(
        name=name,
        description=f"test tool {name}",
        parameters={"type": "object", "properties": {}},
        roles=frozenset(roles),  # type: ignore[arg-type]
        read_only=True,
        handler=handler,
    )


def _registry(executed: list[tuple[str, dict]]) -> ToolRegistry:
    return ToolRegistry(
        [
            _spec("read_public", frozenset({"dev", "impl"}), executed),
            _spec("dev_only_read", frozenset({"dev"}), executed),
        ]
    )


def _ctx(role: str) -> ToolContext:
    return ToolContext(
        session=make_session(role),
        role=role,  # type: ignore[arg-type]
        token=TOKEN,
        backend=BackendClient("http://backend.test"),
        config=make_config(),
    )


async def test_registry_specs_filter_by_role_and_execute_enforces_roles() -> None:
    executed: list[tuple[str, dict]] = []
    registry = _registry(executed)

    impl_specs = registry.specs("impl")
    assert [entry["function"]["name"] for entry in impl_specs] == ["read_public"]

    dev_specs = registry.specs("dev")
    assert [entry["function"]["name"] for entry in dev_specs] == [
        "read_public",
        "dev_only_read",
    ]

    with pytest.raises(ToolDenied):
        # An invented hidden tool name must never reach the handler.
        await registry.execute("dev_only_read", {}, _ctx("impl"))
    assert executed == []

    result = await registry.execute("dev_only_read", {}, _ctx("dev"))
    assert result.data == {"ok": True}
    assert [name for name, _ in executed] == ["dev_only_read"]


async def test_registry_execute_denies_an_impl_hidden_tool_without_calling_it() -> None:
    executed: list[tuple[str, dict]] = []
    registry = _registry(executed)

    with pytest.raises(ToolDenied):
        await registry.execute("dev_only_read", {"x": 1}, _ctx("impl"))

    assert executed == []


async def test_loop_only_exposes_impl_tools_and_denies_a_hidden_tool_call() -> None:
    executed: list[tuple[str, dict]] = []
    registry = _registry(executed)
    llm = FakeLLM(
        [
            AssistantTurn(
                content=None,
                tool_calls=[
                    ToolCall(id="call_hidden", name="dev_only_read", arguments="{}")
                ],
            ),
            AssistantTurn(content="当前角色无权调用该工具。", tool_calls=[]),
        ]
    )
    loop = AgentLoop(llm, registry, make_config())

    result = await loop.run(make_session("impl"), "调用隐藏工具", {}, TOKEN)

    # The model never sees the dev-only spec, in the schema or the prompt...
    visible = [entry["function"]["name"] for entry in llm.calls[0]["tools"]]
    assert visible == ["read_public"]
    assert "dev_only_read" not in visible
    system_prompt = llm.calls[0]["messages"][0]["content"]
    assert _listed_tools(system_prompt) == ["read_public"]
    assert "dev_only_read" not in system_prompt

    # ...and an invented call is denied by the registry, not executed.
    assert executed == []
    assert result.reply == "当前角色无权调用该工具。"
    assert len(result.trace) == 1
    assert result.trace[0]["status"] == "error"
    tool_message = next(
        message
        for message in llm.calls[1]["messages"]
        if message.get("role") == "tool"
    )
    payload = json.loads(tool_message["content"])
    assert payload["tool"] == "dev_only_read"
    assert "无权" in payload["data"]["error"]


async def test_tool_with_no_roles_is_hidden_and_denied_for_every_role() -> None:
    executed: list[tuple[str, dict]] = []
    registry = ToolRegistry([_spec("locked_tool", frozenset(), executed)])

    assert registry.specs("dev") == []
    assert registry.specs("impl") == []
    for role in ("dev", "impl"):
        with pytest.raises(ToolDenied):
            await registry.execute("locked_tool", {}, _ctx(role))
    assert executed == []


def test_prompt_tool_list_equals_registry_specs_for_each_role() -> None:
    registry = _registry([])

    for role in ("dev", "impl"):
        names = [entry["function"]["name"] for entry in registry.specs(role)]
        prompt = build_system_prompt(role, {}, NOW, TZ, tool_names=names)
        assert _listed_tools(prompt) == names


def test_impl_prompt_allows_availability_summaries_but_not_paths_or_graphs() -> None:
    prompt = build_system_prompt("impl", {}, NOW, TZ)

    assert "可用性摘要" in prompt
    assert "必须指定管线" in prompt
    assert "模型路径" in prompt
    assert "原始图" in prompt
    assert "研发角色" not in prompt
