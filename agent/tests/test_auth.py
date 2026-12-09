"""Tests for role resolution against the backend ``/api/v1/whoami`` endpoint."""

from __future__ import annotations

import hashlib
import logging

import pytest

from agent import auth
from agent.auth import hash_token, resolve_role
from agent.backend import BackendError

TOKEN_DEV = "tok-dev-SUPER-SECRET-0123456789"
TOKEN_IMPL = "tok-impl-SUPER-SECRET-abcdefghij"
TOKEN_ANON = "tok-anon-SUPER-SECRET-zzzzzzzzzz"


class FakeClock:
    """Deterministic monotonic clock for cache-expiry tests."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeBackend:
    """Records whoami calls; returns/raises per-token canned responses."""

    def __init__(self, responses: dict[str, object]) -> None:
        self.responses = responses
        self.calls: list[dict[str, str]] = []

    async def get_json(
        self,
        path: str,
        token: str,
        params: dict | None = None,
        timeout_s: float | None = None,
    ) -> dict:
        self.calls.append({"path": path, "token": token})
        response = self.responses[token]
        if isinstance(response, Exception):
            raise response
        assert isinstance(response, dict)
        return response


@pytest.fixture(autouse=True)
def clear_role_cache() -> None:
    """Each test starts with an empty role cache."""

    auth._role_cache.clear()
    yield
    auth._role_cache.clear()


def backend_with(**responses: object) -> FakeBackend:
    return FakeBackend(responses)


# --------------------------------------------------------------------------- #
# hash_token
# --------------------------------------------------------------------------- #


def test_hash_token_is_sha256_hex() -> None:
    digest = hash_token("secret-token")

    assert digest == hashlib.sha256(b"secret-token").hexdigest()
    assert len(digest) == 64
    assert all(char in "0123456789abcdef" for char in digest)
    assert hash_token("secret-token") == digest
    assert hash_token("other-token") != digest
    assert hash_token("令牌") == hashlib.sha256("令牌".encode()).hexdigest()


# --------------------------------------------------------------------------- #
# happy path / whoami request shape
# --------------------------------------------------------------------------- #


async def test_dev_role_is_accepted_and_uses_whoami_path() -> None:
    backend = backend_with(**{TOKEN_DEV: {"role": "dev", "auth_enabled": True}})

    role = await resolve_role(backend, TOKEN_DEV)

    assert role == "dev"
    assert backend.calls == [{"path": "/api/v1/whoami", "token": TOKEN_DEV}]


async def test_impl_role_is_accepted() -> None:
    backend = backend_with(**{TOKEN_IMPL: {"role": "impl", "auth_enabled": True}})

    assert await resolve_role(backend, TOKEN_IMPL) == "impl"


@pytest.mark.parametrize(
    "payload",
    [
        {"role": "anon", "auth_enabled": True},
        {"role": "admin"},
        {"role": "DEV"},
        {"role": ""},
        {"role": None},
        {"role": 1},
        {"role": ["dev"]},
        {},
    ],
)
async def test_only_dev_and_impl_roles_are_accepted(payload: dict) -> None:
    backend = backend_with(**{TOKEN_ANON: payload})

    assert await resolve_role(backend, TOKEN_ANON) is None


# --------------------------------------------------------------------------- #
# backend failures fail closed
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (401, "http_401"),
        (403, "forbidden"),
        (500, "http_500"),
        (502, "bad_json"),
        (503, "timeout"),
        (503, "backend_unreachable"),
    ],
)
async def test_whoami_failures_mean_no_role(status: int, code: str) -> None:
    backend = backend_with(
        **{TOKEN_DEV: BackendError(status, code, "backend rejected request")}
    )

    assert await resolve_role(backend, TOKEN_DEV) is None


async def test_error_echoing_token_is_swallowed_without_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    backend = backend_with(
        **{
            TOKEN_DEV: BackendError(
                401,
                f"auth_{TOKEN_DEV}",
                f"bad Authorization: Bearer {TOKEN_DEV}",
            )
        }
    )

    assert await resolve_role(backend, TOKEN_DEV) is None
    assert TOKEN_DEV not in caplog.text


# --------------------------------------------------------------------------- #
# caching
# --------------------------------------------------------------------------- #


async def test_second_call_for_same_token_is_served_from_cache() -> None:
    backend = backend_with(**{TOKEN_DEV: {"role": "dev"}})

    assert await resolve_role(backend, TOKEN_DEV) == "dev"
    assert await resolve_role(backend, TOKEN_DEV) == "dev"

    assert len(backend.calls) == 1


async def test_cache_is_keyed_per_token() -> None:
    backend = backend_with(
        **{
            TOKEN_DEV: {"role": "dev"},
            TOKEN_IMPL: {"role": "impl"},
        }
    )

    assert await resolve_role(backend, TOKEN_DEV) == "dev"
    assert await resolve_role(backend, TOKEN_IMPL) == "impl"
    assert await resolve_role(backend, TOKEN_DEV) == "dev"

    assert len(backend.calls) == 2


async def test_cached_role_expires_after_sixty_seconds(monkeypatch) -> None:
    clock = FakeClock()
    monkeypatch.setattr(auth, "_clock", clock)
    backend = backend_with(**{TOKEN_DEV: {"role": "dev"}})

    assert await resolve_role(backend, TOKEN_DEV) == "dev"
    clock.advance(59)
    assert await resolve_role(backend, TOKEN_DEV) == "dev"
    assert len(backend.calls) == 1

    clock.advance(2)  # 61s after the first lookup
    assert await resolve_role(backend, TOKEN_DEV) == "dev"
    assert len(backend.calls) == 2


async def test_rejected_roles_are_not_cached() -> None:
    backend = backend_with(**{TOKEN_ANON: {"role": "anon"}})

    assert await resolve_role(backend, TOKEN_ANON) is None
    assert await resolve_role(backend, TOKEN_ANON) is None

    assert len(backend.calls) == 2


async def test_cache_never_stores_the_raw_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    backend = backend_with(**{TOKEN_DEV: {"role": "dev"}})

    assert await resolve_role(backend, TOKEN_DEV) == "dev"

    cached_keys = list(auth._role_cache)
    assert cached_keys == [hash_token(TOKEN_DEV)]
    assert TOKEN_DEV not in "".join(cached_keys)
    assert TOKEN_DEV not in repr(auth._role_cache)
    assert TOKEN_DEV not in caplog.text
