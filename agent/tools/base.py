"""Tool interfaces shared by the agent loop and concrete tool modules.

Concrete tools live in sibling modules and export ``TOOLS: list[ToolSpec]``
(assembled into a :class:`ToolRegistry` in Task 13). A tool is a JSON-schema
description plus an async handler; the registry enforces the role allowlist and
the loop only ever sees the specs for the current role.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..auth import Role
from ..backend import BackendClient
from ..config import AgentConfig
from ..sessions import Session

if TYPE_CHECKING:  # pragma: no cover - only needed by type checkers
    # Imported for the annotation only: actions.py imports tools in Task 14 and
    # a runtime import here would create a cycle.
    from ..actions import ActionStore

ALL_ROLES: frozenset[Role] = frozenset({"dev", "impl"})

ToolHandler = Callable[[dict[str, Any], "ToolContext"], Awaitable["ToolResult"]]


@dataclass(frozen=True)
class ToolSpec:
    """One callable tool: OpenAI function schema plus role gate and handler."""

    name: str
    description: str
    parameters: dict[str, Any]
    roles: frozenset[Role]
    read_only: bool
    handler: ToolHandler

    def __post_init__(self) -> None:
        # Accept any iterable/set literal for ergonomics while storing an
        # immutable, membership-testable value.
        object.__setattr__(self, "roles", frozenset(self.roles))

    def openai_spec(self) -> dict[str, Any]:
        """Return the ``tools`` entry sent to the OpenAI-compatible gateway."""

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolResult:
    """A tool's output: compact LLM data, optional UI card, optional action."""

    data: dict[str, Any]
    card: dict[str, Any] | None = None
    pending_action: dict[str, Any] | None = None


@dataclass
class ToolContext:
    """Everything a tool may use for one chat turn.

    The bearer token is forwarded to the backend; it is never logged or
    persisted in the session. ``actions`` stays a forward reference to avoid an
    import cycle with ``agent.actions`` (Task 14). ``turn_flags`` is created
    fresh for every ``AgentLoop.run`` call, so tools can enforce once-per-turn
    limits (for example ``selfcheck_pipeline``).
    """

    session: Session
    role: Role
    token: str
    backend: BackendClient
    config: AgentConfig
    actions: "ActionStore | None" = None
    turn_flags: dict[str, Any] = field(default_factory=dict)
    request_id: str = ""


class ToolError(Exception):
    """Base class for tool lookup/execution failures."""

    def __init__(self, tool: str, message: str) -> None:
        self.tool = tool
        self.message = message
        super().__init__(f"{message}: {tool}")


class ToolNotFound(ToolError):
    """The requested tool is not registered."""

    def __init__(self, tool: str) -> None:
        super().__init__(tool, "unknown tool")


class ToolDenied(ToolError):
    """The current role may not call the requested tool."""

    def __init__(self, tool: str) -> None:
        super().__init__(tool, "tool not allowed for role")


class ToolRegistry:
    """Role-filtered lookup and execution over a fixed set of tools."""

    def __init__(self, tools: Iterable[ToolSpec] = ()) -> None:
        self._tools: dict[str, ToolSpec] = {}
        for spec in tools:
            if spec.name in self._tools:
                raise ValueError(f"duplicate tool name: {spec.name}")
            self._tools[spec.name] = spec

    def specs(self, role: Role) -> list[dict[str, Any]]:
        """OpenAI ``tools`` entries visible to ``role``, in registration order."""

        return [
            spec.openai_spec()
            for spec in self._tools.values()
            if role in spec.roles
        ]

    def get(self, name: str) -> ToolSpec | None:
        """Return the registered spec, or ``None`` for an unknown name."""

        return self._tools.get(name)

    async def execute(self, name: str, args: dict, ctx: ToolContext) -> ToolResult:
        """Execute ``name`` after enforcing the role allowlist.

        Raises :class:`ToolNotFound` for unknown names and :class:`ToolDenied`
        when the role is not allowed; handler exceptions propagate so the loop
        can turn them into an error tool result.
        """

        spec = self._tools.get(name)
        if spec is None:
            raise ToolNotFound(name)
        if ctx.role not in spec.roles:
            raise ToolDenied(name)
        return await spec.handler(args, ctx)
