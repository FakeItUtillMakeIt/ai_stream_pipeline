"""Direct tests for the shared epoch-millisecond range helpers.

Both one-sided semantics are pinned here because the alert/report resolver
defaults and clamps while the evidence resolver must pass one-sided bounds
through untouched. Centralizing them must not change either behavior.
"""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from agent.ranges import (
    MAX_RANGE_MS,
    RangeError,
    day_start_ms,
    resolve_optional_range,
    resolve_range,
    today_range_ms,
)

TZ = "Asia/Shanghai"
NOW_MS = 1_800_000_000_000


def _local(value_ms: int, tz: str = TZ) -> datetime:
    return datetime.fromtimestamp(value_ms / 1000, ZoneInfo(tz))


def test_today_range_starts_at_local_midnight() -> None:
    from_ms, to_ms = today_range_ms(TZ)

    assert 0 < from_ms <= to_ms
    start = _local(from_ms)
    assert (
        start.hour,
        start.minute,
        start.second,
        start.microsecond,
    ) == (0, 0, 0, 0)
    assert to_ms - from_ms < 86400 * 1000


def test_today_range_falls_back_to_utc_for_an_unknown_zone() -> None:
    from_ms, _ = today_range_ms("Not/AZone")

    start = datetime.fromtimestamp(from_ms / 1000, timezone.utc)
    assert (start.hour, start.minute, start.second) == (0, 0, 0)


def test_day_start_uses_the_requested_zone() -> None:
    start_ms = day_start_ms(NOW_MS, TZ)

    assert start_ms <= NOW_MS
    start = _local(start_ms)
    assert (start.hour, start.minute, start.second) == (0, 0, 0)
    assert day_start_ms(start_ms, TZ) == start_ms


def test_resolve_range_defaults_to_today() -> None:
    from_ms, to_ms, warnings = resolve_range(
        {}, TZ, source="test", now_ms=NOW_MS
    )

    expected_from = day_start_ms(NOW_MS, TZ)
    assert from_ms == expected_from
    assert to_ms == max(expected_from, NOW_MS)
    assert warnings == []


def test_resolve_range_fills_one_sided_bounds() -> None:
    from_ms, to_ms, _ = resolve_range(
        {"from": NOW_MS - 1000}, TZ, now_ms=NOW_MS
    )
    assert (from_ms, to_ms) == (NOW_MS - 1000, NOW_MS)

    end = NOW_MS - 3_600_000
    from_ms, to_ms, _ = resolve_range({"to": end}, TZ, now_ms=NOW_MS)
    assert to_ms == end
    assert from_ms == day_start_ms(end, TZ)


@pytest.mark.parametrize(
    "args",
    [
        {"from": 2000, "to": 1000},
        {"from": "not-a-number"},
        {"to": -5},
        {"from": True},
        {"to": 1.5},
    ],
)
def test_resolve_range_rejects_invalid_arguments(args: dict) -> None:
    with pytest.raises(RangeError):
        resolve_range(args, TZ)


def test_resolve_range_clamps_a_long_span_with_a_warning() -> None:
    to_ms = NOW_MS
    start = to_ms - 40 * 86400 * 1000

    from_ms, out_to, warnings = resolve_range(
        {"from": start, "to": to_ms}, TZ, source="test"
    )

    assert out_to == to_ms
    assert out_to - from_ms == MAX_RANGE_MS
    assert warnings == [
        {
            "source": "test",
            "error": "时间范围超过 31 天，已截取最近 31 天",
        }
    ]


def test_optional_range_keeps_one_sided_bounds_unclamped() -> None:
    # Evidence allows an open-ended from or to; the alert resolver would fill
    # the missing side and clamp, which would silently narrow the query.
    from_ms, to_ms, warnings = resolve_optional_range(
        {"from": 1}, source="evidence"
    )
    assert (from_ms, to_ms) == (1, None)
    assert warnings == []

    from_ms, to_ms, warnings = resolve_optional_range(
        {"to": NOW_MS}, source="evidence"
    )
    assert (from_ms, to_ms) == (None, NOW_MS)
    assert warnings == []


def test_optional_range_clamps_only_when_both_bounds_are_present() -> None:
    to_ms = NOW_MS
    from_ms = to_ms - 40 * 86400 * 1000

    out_from, out_to, warnings = resolve_optional_range(
        {"from": from_ms, "to": to_ms}, source="evidence"
    )

    assert out_to == to_ms
    assert out_to - out_from == MAX_RANGE_MS
    assert warnings == [
        {
            "source": "evidence",
            "error": "时间范围超过 31 天，已截取最近 31 天",
        }
    ]


def test_optional_range_rejects_an_inverted_span() -> None:
    with pytest.raises(RangeError):
        resolve_optional_range({"from": 2000, "to": 1000}, source="evidence")
