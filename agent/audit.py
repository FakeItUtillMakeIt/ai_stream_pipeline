"""Append-only JSONL audit trail for tool calls and confirmed actions.

Each line is written to ``<audit_dir>/audit-YYYYMMDD.jsonl`` in the configured
timezone. The record is deliberately metadata-only: a bounded, redacted
``args_summary`` and ``result_summary``, never the raw bearer token, full
conversation, or full tool payload. The model-supplied ``tool`` name is
redacted and capped at 64 chars. Action lines carry the action id and
confirmation decision; the token is represented only by its SHA-256 hash.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .config import DEFAULT_TZ
from .redact import redact_obj, redact_text

ARGS_SUMMARY_MAX = 500
RESULT_SUMMARY_MAX = 300
TOOL_MAX = 64


def _zone(tz: str):
    try:
        return ZoneInfo(tz)
    except Exception:
        return timezone.utc


def summarize_args(args: Any) -> str:
    """Return a bounded, redacted JSON summary of tool/action arguments."""

    try:
        text = json.dumps(
            redact_obj(args),
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
    except (TypeError, ValueError):
        text = "{}"
    return _bounded(redact_text(text), ARGS_SUMMARY_MAX)


def summarize_tool_result(
    data: Any,
    *,
    error: str | None = None,
    pending_action: dict | None = None,
) -> str:
    """Summarize a tool outcome without storing full result payloads."""

    if error is not None:
        return _bounded(redact_text(error), RESULT_SUMMARY_MAX)
    if pending_action is not None:
        action_id = pending_action.get("action_id")
        if isinstance(action_id, str) and action_id:
            return f"pending_action:{action_id}"
        return "pending_action"
    if isinstance(data, dict):
        keys = [key for key in data if isinstance(key, str)]
        summary = "keys:" + ",".join(sorted(keys)[:16])
        return _bounded(summary, RESULT_SUMMARY_MAX)
    if data is None:
        return ""
    return _bounded(type(data).__name__, RESULT_SUMMARY_MAX)


def summarize_action_result(result: Any) -> str:
    """Extract the user-facing action message for the audit result column."""

    if isinstance(result, dict):
        message = result.get("message")
        if isinstance(message, str):
            return _bounded(redact_text(message), RESULT_SUMMARY_MAX)
        status = result.get("status")
        if isinstance(status, str):
            return _bounded(redact_text(status), RESULT_SUMMARY_MAX)
    return ""


def _bounded(text: str, limit: int) -> str:
    if not isinstance(text, str):
        return ""
    return text if len(text) <= limit else text[:limit]


class AuditLogger:
    """Thread-safe JSONL writer; audit failures never break a request."""

    def __init__(
        self,
        audit_dir: str,
        *,
        tz: str = DEFAULT_TZ,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.audit_dir = Path(audit_dir or ".")
        self.tz = tz
        self._clock = clock
        self._lock = threading.Lock()

    def log(
        self,
        *,
        tool: str,
        status: str,
        latency_ms: int = 0,
        request_id: str | None = None,
        session_id: str | None = None,
        role: str | None = None,
        token_hash: str | None = None,
        args_summary: str = "",
        action_id: str | None = None,
        confirmed: bool | None = None,
        result_summary: str = "",
    ) -> dict[str, Any] | None:
        """Append one audit line; return it, or ``None`` when writing failed."""

        timestamp = self._clock()
        try:
            stamp = datetime.fromtimestamp(
                timestamp, _zone(self.tz)
            ).strftime("%Y%m%d")
            ts = datetime.fromtimestamp(
                timestamp, _zone(self.tz)
            ).isoformat(timespec="milliseconds")
        except (OverflowError, OSError, ValueError):
            stamp = "00000000"
            ts = ""

        line: dict[str, Any] = {
            "ts": ts,
            "request_id": request_id,
            "session_id": session_id,
            "role": role,
            "token_hash": token_hash,
            "tool": _bounded(
                redact_text(tool if isinstance(tool, str) else str(tool)),
                TOOL_MAX,
            ),
            "args_summary": _bounded(
                redact_text(args_summary or ""), ARGS_SUMMARY_MAX
            ),
            "status": status,
            "latency_ms": max(0, int(latency_ms)),
            "action_id": action_id,
            "confirmed": confirmed,
            "result_summary": _bounded(
                redact_text(result_summary or ""), RESULT_SUMMARY_MAX
            ),
        }

        path = self.audit_dir / f"audit-{stamp}.jsonl"
        try:
            with self._lock:
                os.makedirs(self.audit_dir, exist_ok=True)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(line, ensure_ascii=False, default=str)
                    )
                    handle.write("\n")
        except OSError:
            # Logging is best-effort: a broken/unwritable volume must not take
            # down chat or confirmation. There is no token in the line anyway.
            return None
        return line


__all__ = [
    "ARGS_SUMMARY_MAX",
    "RESULT_SUMMARY_MAX",
    "TOOL_MAX",
    "AuditLogger",
    "summarize_action_result",
    "summarize_args",
    "summarize_tool_result",
]
