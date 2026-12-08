"""Role resolution for the Sevnce AI Pipe assistant.

Roles come from the backend's ``GET /api/v1/whoami`` endpoint. Only ``dev`` and
``impl`` are accepted; anonymous, unknown, and failed lookups all resolve to
``None`` so callers can fail closed. Successful roles are cached in memory for
60 seconds keyed by a SHA-256 hash of the bearer token; the raw token is never
stored or logged.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Callable
from typing import Literal

from .backend import BackendClient, BackendError

Role = Literal["dev", "impl"]

WHOAMI_PATH = "/api/v1/whoami"
ROLE_CACHE_TTL_S = 60.0

_ALLOWED_ROLES: dict[str, Role] = {"dev": "dev", "impl": "impl"}

# token_hash -> (role, expires_at); the raw token is never a key or a value.
_role_cache: dict[str, tuple[Role, float]] = {}
_role_cache_lock = asyncio.Lock()
_clock: Callable[[], float] = time.monotonic


def hash_token(token: str) -> str:
    """Return the lowercase SHA-256 hex digest used as the cache key."""

    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _prune_expired(now: float) -> None:
    expired = [
        token_hash
        for token_hash, (_, expires_at) in _role_cache.items()
        if expires_at <= now
    ]
    for token_hash in expired:
        _role_cache.pop(token_hash, None)


async def _fetch_role(backend: BackendClient, token: str) -> Role | None:
    """Ask the backend for the token's role; any failure means "no role"."""

    try:
        payload = await backend.get_json(WHOAMI_PATH, token)
    except BackendError:
        # 401/403/404/500, timeout, unreachable, or bad JSON: fail closed.
        return None

    raw_role = payload.get("role")
    if not isinstance(raw_role, str):
        return None
    return _ALLOWED_ROLES.get(raw_role)


async def resolve_role(backend: BackendClient, token: str) -> Role | None:
    """Resolve ``token`` to ``dev``/``impl``, caching successful roles 60s."""

    token_hash = hash_token(token)
    now = _clock()

    async with _role_cache_lock:
        cached = _role_cache.get(token_hash)
        if cached is not None and now < cached[1]:
            return cached[0]
        _role_cache.pop(token_hash, None)

    role = await _fetch_role(backend, token)
    if role is None:
        return None

    now = _clock()
    async with _role_cache_lock:
        _prune_expired(now)
        _role_cache[token_hash] = (role, now + ROLE_CACHE_TTL_S)
    return role
