"""Structured UI cards returned alongside a tool's compact LLM data.

Cards are built only from tool output, never from model text, so the browser
renders authoritative numbers. Card deep links are role-scoped here: only
``dev`` gets the editor link, while ``impl`` gets the implementation console,
wall, and alert views.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from .auth import Role


def card(
    type: str,
    title: str,
    data: Any,
    actions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build one UI card.

    ``type`` is one of the known card types (``situation``, ``pipelines``,
    ``pipeline_detail``, ``selfcheck``, ``health`` and the types added by later
    tool modules). ``actions`` is an optional list of ``{label, href}`` links.
    """

    payload: dict[str, Any] = {"type": type, "title": title, "data": data}
    if actions:
        payload["actions"] = [dict(action) for action in actions]
    return payload


def role_actions(
    role: Role,
    pipeline_id: str | None = None,
) -> list[dict[str, str]]:
    """Return the common deep links for ``role``.

    Dev cards additionally carry "在编辑器打开"; implementation cards never do
    (the editor is a dev-only view). A pipeline-specific editor link is emitted
    when ``pipeline_id`` is supplied.
    """

    actions: list[dict[str, str]] = [
        {"label": "实施台", "href": "#/impl"},
        {"label": "大屏", "href": "#/wall"},
        {"label": "告警", "href": "#/alerts"},
    ]
    if role == "dev":
        if pipeline_id:
            href = f"#/editor?id={quote(pipeline_id, safe='')}"
        else:
            href = "#/editor"
        actions.insert(0, {"label": "在编辑器打开", "href": href})
    return actions
