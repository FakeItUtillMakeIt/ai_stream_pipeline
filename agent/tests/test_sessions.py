"""Tests for the in-memory, token-bound session store."""

from __future__ import annotations

import pytest

from agent.sessions import Session, SessionStore

HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64
TTL_S = 1800  # 30 minutes


class FakeClock:
    """Deterministic monotonic clock for TTL/LRU tests."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def store(clock: FakeClock) -> SessionStore:
    return SessionStore(ttl_s=TTL_S, clock=clock)


# --------------------------------------------------------------------------- #
# creation / lookup
# --------------------------------------------------------------------------- #


def test_get_or_create_returns_a_long_random_session(store: SessionStore, clock: FakeClock) -> None:
    session = store.get_or_create(None, HASH_A, "dev")

    assert isinstance(session, Session)
    assert len(session.session_id) >= 32
    assert session.session_id.startswith("s_")
    assert session.token_hash == HASH_A
    assert session.role == "dev"
    assert session.messages == []
    assert session.context == {}
    assert session.created_at == clock.now
    assert session.last_used == clock.now

    other = store.get_or_create(None, HASH_A, "dev")
    assert other.session_id != session.session_id


def test_default_max_sessions_is_one_hundred(clock: FakeClock) -> None:
    store = SessionStore(ttl_s=TTL_S, clock=clock)

    assert store.ttl_s == TTL_S
    assert store.max_sessions == 100


def test_same_session_is_reused_for_matching_token_hash(
    store: SessionStore, clock: FakeClock
) -> None:
    session = store.get_or_create(None, HASH_A, "dev")
    session.messages.append({"role": "user", "content": "hi"})
    session.context["view"] = "impl"
    clock.advance(10)

    reused = store.get_or_create(session.session_id, HASH_A, "dev")

    assert reused is session
    assert reused.messages == [{"role": "user", "content": "hi"}]
    assert reused.context == {"view": "impl"}
    assert reused.last_used == clock.now


def test_get_requires_the_matching_token_hash(store: SessionStore) -> None:
    session = store.get_or_create(None, HASH_A, "dev")

    assert store.get(session.session_id, HASH_A) is session
    assert store.get(session.session_id, HASH_B) is None
    assert store.get("does-not-exist", HASH_A) is None

    # A rejected lookup must not remove or mutate the owner's session.
    assert store.get(session.session_id, HASH_A) is session


def test_get_or_create_with_foreign_token_hash_never_returns_existing_session(
    store: SessionStore,
) -> None:
    original = store.get_or_create(None, HASH_A, "dev")
    original.messages.append({"role": "user", "content": "private"})

    foreign = store.get_or_create(original.session_id, HASH_B, "impl")

    assert foreign.session_id != original.session_id
    assert foreign.token_hash == HASH_B
    assert foreign.messages == []
    assert store.get(original.session_id, HASH_A) is original
    assert original.messages == [{"role": "user", "content": "private"}]
    assert store.get(original.session_id, HASH_B) is None


def test_get_or_create_refreshes_role_for_same_token(
    store: SessionStore,
) -> None:
    session = store.get_or_create(None, HASH_A, "impl")

    refreshed = store.get_or_create(session.session_id, HASH_A, "dev")

    assert refreshed is session
    assert refreshed.role == "dev"


# --------------------------------------------------------------------------- #
# TTL eviction
# --------------------------------------------------------------------------- #


def test_session_expires_after_ttl(store: SessionStore, clock: FakeClock) -> None:
    session = store.get_or_create(None, HASH_A, "dev")

    clock.advance(TTL_S + 1)
    assert store.get(session.session_id, HASH_A) is None


def test_ttl_is_idle_based_and_slides_on_access(
    store: SessionStore, clock: FakeClock
) -> None:
    session = store.get_or_create(None, HASH_A, "dev")

    clock.advance(TTL_S - 100)
    assert store.get(session.session_id, HASH_A) is session

    clock.advance(TTL_S - 100)  # well past the original TTL, but only 1700s idle
    assert store.get(session.session_id, HASH_A) is session

    clock.advance(TTL_S + 1)
    assert store.get(session.session_id, HASH_A) is None


def test_get_or_create_after_expiry_starts_a_fresh_session(
    store: SessionStore, clock: FakeClock
) -> None:
    old = store.get_or_create(None, HASH_A, "dev")
    old.messages.append({"role": "user", "content": "old"})
    clock.advance(TTL_S + 1)

    fresh = store.get_or_create(old.session_id, HASH_A, "dev")

    assert fresh.session_id != old.session_id
    assert fresh.messages == []


# --------------------------------------------------------------------------- #
# LRU eviction
# --------------------------------------------------------------------------- #


def test_max_sessions_evicts_the_least_recently_used(clock: FakeClock) -> None:
    store = SessionStore(ttl_s=TTL_S, max_sessions=2, clock=clock)

    first = store.get_or_create(None, HASH_A, "dev")
    clock.advance(1)
    second = store.get_or_create(None, HASH_B, "impl")
    clock.advance(1)
    assert store.get(first.session_id, HASH_A) is first  # first becomes MRU
    clock.advance(1)
    third = store.get_or_create(None, HASH_C, "dev")

    assert store.get(first.session_id, HASH_A) is first
    assert store.get(third.session_id, HASH_C) is third
    assert store.get(second.session_id, HASH_B) is None


def test_default_capacity_evicts_the_oldest_session(clock: FakeClock) -> None:
    store = SessionStore(ttl_s=TTL_S, clock=clock)

    sessions = []
    for _ in range(101):
        sessions.append(store.get_or_create(None, HASH_A, "dev"))
        clock.advance(1)

    assert store.get(sessions[0].session_id, HASH_A) is None
    assert store.get(sessions[1].session_id, HASH_A) is sessions[1]


# --------------------------------------------------------------------------- #
# reset
# --------------------------------------------------------------------------- #


def test_reset_removes_the_session(store: SessionStore) -> None:
    session = store.get_or_create(None, HASH_A, "dev")

    store.reset(session.session_id, HASH_A)

    assert store.get(session.session_id, HASH_A) is None


def test_reset_requires_the_matching_token_hash(store: SessionStore) -> None:
    session = store.get_or_create(None, HASH_A, "dev")

    store.reset(session.session_id, HASH_B)

    assert store.get(session.session_id, HASH_A) is session


def test_reset_unknown_session_is_a_noop(store: SessionStore) -> None:
    store.reset("does-not-exist", HASH_A)


# --------------------------------------------------------------------------- #
# configuration guards
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ttl_s": 0},
        {"ttl_s": -1},
        {"ttl_s": TTL_S, "max_sessions": 0},
        {"ttl_s": TTL_S, "max_sessions": -5},
    ],
)
def test_invalid_limits_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SessionStore(**kwargs)
