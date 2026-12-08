"""Assemble the read-only tool catalogue into one registry.

Task 13 wires the seven read-tool modules (system, pipelines, alerts, evidence,
logs, catalog, report) into a single :class:`~agent.tools.base.ToolRegistry`.
Task 14 appends the ``request_*`` action tools here; nothing in this module
performs writes.
"""

from __future__ import annotations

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


def build_read_registry() -> ToolRegistry:
    """Return a fresh registry containing every read-only tool."""

    return ToolRegistry(READ_TOOLS)
