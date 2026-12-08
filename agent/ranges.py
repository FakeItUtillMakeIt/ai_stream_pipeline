"""Shared epoch-millisecond time range helpers.

Every alert/report/evidence tool uses the same clock arithmetic, but two
resolvers are required because their semantics differ:

* :func:`resolve_range` (alerts, stats, reports) defaults an empty request to
  "today in the configured timezone", fills a missing side, rejects an
  inverted span, and clamps spans longer than 31 days.
* :func:`resolve_optional_range` (evidence) keeps one-sided bounds untouched
  and only validates/clamps when both bounds are supplied.

Keeping both in one module means the duplicated helpers cannot drift while
their distinct contracts stay explicit and directly tested.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo

MAX_RANGE_MS = 31 * 86400 * 1000

_RANGE_CLAMPED = "时间范围超过 31 天，已截取最近 31 天"


class RangeError(ValueError):
    """An invalid range argument that should become an error tool result."""


def zone(tz_name: str) -> tzinfo:
    """Return ``tz_name`` or UTC when the configured zone is unknown."""

    try:
        return ZoneInfo(tz_name)
    except Exception:
        return timezone.utc


def today_range_ms(tz_name: str) -> tuple[int, int]:
    """Return ``[today 00:00, now]`` in epoch milliseconds for ``tz_name``."""

    return _today_range_at(int(time.time() * 1000), tz_name)


def _today_range_at(now_ms: int, tz_name: str) -> tuple[int, int]:
    now = datetime.fromtimestamp(now_ms / 1000, zone(tz_name))
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    from_ms = int(start.timestamp() * 1000)
    return from_ms, max(from_ms, int(now_ms))


def day_start_ms(value_ms: int, tz_name: str) -> int:
    """Return local midnight of ``value_ms`` in epoch milliseconds."""

    value = datetime.fromtimestamp(value_ms / 1000, zone(tz_name))
    start = value.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(start.timestamp() * 1000)


def epoch_ms(value: Any, name: str) -> int | None:
    """Validate an optional positive epoch-millisecond integer argument."""

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise RangeError(f"{name} 必须是 epoch 毫秒整数")
    if value <= 0:
        raise RangeError(f"{name} 必须大于 0")
    return value


def resolve_range(
    args: dict,
    tz_name: str,
    *,
    source: str = "",
    now_ms: int | None = None,
) -> tuple[int, int, list[dict]]:
    """Resolve required ``from``/``to`` bounds, defaulting to today.

    A missing ``to`` defaults to now; a missing ``from`` defaults to local
    midnight of ``to``. Spans longer than 31 days are clamped to the latest 31
    days with a warning keyed by ``source``.
    """

    from_ms = epoch_ms(args.get("from"), "from")
    to_ms = epoch_ms(args.get("to"), "to")
    warnings: list[dict] = []

    if from_ms is None and to_ms is None:
        if now_ms is None:
            return (*today_range_ms(tz_name), warnings)
        return (*_today_range_at(now_ms, tz_name), warnings)
    if from_ms is None:
        from_ms = day_start_ms(to_ms, tz_name)  # type: ignore[arg-type]
    if to_ms is None:
        to_ms = (
            int(time.time() * 1000)
            if now_ms is None
            else int(now_ms)
        )
    if to_ms < from_ms:
        raise RangeError("to 必须大于等于 from")
    if to_ms - from_ms > MAX_RANGE_MS:
        from_ms = to_ms - MAX_RANGE_MS
        warnings.append({"source": source, "error": _RANGE_CLAMPED})
    return from_ms, to_ms, warnings


def resolve_optional_range(
    args: dict,
    *,
    source: str = "",
) -> tuple[int | None, int | None, list[dict]]:
    """Resolve independent optional bounds for evidence queries.

    One-sided bounds are forwarded exactly as supplied (the backend can filter
    on either side). Only a complete range is checked for order and clamped to
    31 days.
    """

    from_ms = epoch_ms(args.get("from"), "from")
    to_ms = epoch_ms(args.get("to"), "to")
    warnings: list[dict] = []
    if from_ms is not None and to_ms is not None:
        if to_ms < from_ms:
            raise RangeError("to 必须大于等于 from")
        if to_ms - from_ms > MAX_RANGE_MS:
            from_ms = to_ms - MAX_RANGE_MS
            warnings.append({"source": source, "error": _RANGE_CLAMPED})
    return from_ms, to_ms, warnings
