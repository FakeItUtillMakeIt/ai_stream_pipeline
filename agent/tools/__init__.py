"""Assemble the read-only and confirmed-action tool catalogues.

The read tools can run anywhere in the loop. The ``request_*`` action tools
never write: they only freeze a pending action for ``POST /agent/confirm``.
"""

from __future__ import annotations

from .actions import TOOLS as ACTION_TOOLS
from .alerts import TOOLS as ALERT_TOOLS
from .base import ToolRegistry, ToolSpec
from .catalog import TOOLS as CATALOG_TOOLS
from .evidence import TOOLS as EVIDENCE_TOOLS
from .logs import TOOLS as LOGS_TOOLS
from .pipelines import TOOLS as PIPELINE_TOOLS
from .report import TOOLS as REPORT_TOOLS
from .system import TOOLS as SYSTEM_TOOLS

#: Every read-only tool, in the order exposed to the model.
READ_TOOLS: list[ToolSpec] = [
    *SYSTEM_TOOLS,
    *PIPELINE_TOOLS,
    *ALERT_TOOLS,
    *EVIDENCE_TOOLS,
    *LOGS_TOOLS,
    *CATALOG_TOOLS,
    *REPORT_TOOLS,
]

#: Pending-action tools; they create confirmation cards, never execute writes.
WRITE_REQUEST_TOOLS: list[ToolSpec] = [*ACTION_TOOLS]

#: The full v1 catalogue exposed to dev/impl (read tools + action requests).
ALL_TOOLS: list[ToolSpec] = [*READ_TOOLS, *WRITE_REQUEST_TOOLS]


def build_read_registry() -> ToolRegistry:
    """Return a fresh registry containing only the read-only tools."""

    return ToolRegistry(READ_TOOLS)


def build_registry() -> ToolRegistry:
    """Return a fresh registry with every read and ``request_*`` tool."""

    return ToolRegistry(ALL_TOOLS)


__all__ = [
    "ACTION_TOOLS",
    "ALL_TOOLS",
    "READ_TOOLS",
    "WRITE_REQUEST_TOOLS",
    "build_read_registry",
    "build_registry",
]
