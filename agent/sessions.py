"""In-memory, token-bound chat session store.

Sessions live only in this process: no token, message, or context is persisted.
Each session is bound to the SHA-256 hash of the caller's bearer token, so a
guessed or leaked session id cannot be reused with a different token. Sessions
expire after a configurable TTL (30 minutes in the shipped config) and the
store keeps at most 100, evicting the least recently used entry first.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from .auth import Role


@dataclass
class Session:
    """One chat session. Never holds the raw bearer token."""

    session_id: str
    token_hash: str
    role: Role
    messages: list[dict]
    context: dict
    created_at: float
    last_used: float


class SessionStore:
    """In-memory LRU store of chat sessions.

    The public API is synchronous, so the session map is guarded by a
    :class:`threading.Lock`; the async role cache in :mod:`agent.auth` uses
    :class:`asyncio.Lock` instead.
    """

    def __init__(
        self,
        ttl_s: int,
        max_sessions: int = 100,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be > 0")
        if max_sessions < 1:
            raise ValueError("max_sessions must be >= 1")
        self.ttl_s = ttl_s
        self.max_sessions = max_sessions
        self._clock = clock
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def get_or_create(
        self, session_id: str | None, token_hash: str, role: Role
    ) -> Session:
        """Return the token's existing session, or create a fresh one.

        A provided ``session_id`` is only reused when it exists, is unexpired,
        and belongs to ``token_hash``. Otherwise a brand-new random id is
        issued: a foreign session is never returned, mutated, or taken over.
        """

        now = self._clock()
        with self._lock:
            self._purge_expired(now)

            if session_id is not None:
                existing = self._sessions.get(session_id)
                if existing is not None and existing.token_hash == token_hash:
                    existing.role = role
                    existing.last_used = now
                    self._sessions.move_to_end(session_id)
                    return existing

            session = Session(
                session_id=self._new_session_id(),
                token_hash=token_hash,
                role=role,
                messages=[],
                context={},
                created_at=now,
                last_used=now,
            )
            self._sessions[session.session_id] = session
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
            return session

    def get(self, session_id: str, token_hash: str) -> Session | None:
        """Return the session iff it is live and owned by ``token_hash``."""

        now = self._clock()
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or session.token_hash != token_hash:
                return None
            if now - session.last_used >= self.ttl_s:
                del self._sessions[session_id]
                return None
            session.last_used = now
            self._sessions.move_to_end(session_id)
            return session

    def reset(self, session_id: str, token_hash: str) -> None:
        """Drop the session when ``token_hash`` owns it; no-op otherwise."""

        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or session.token_hash != token_hash:
                return
            del self._sessions[session_id]

    def _new_session_id(self) -> str:
        """Return an unguessable 256-bit session id with the documented prefix."""

        while True:
            candidate = "s_" + secrets.token_urlsafe(32)
            if candidate not in self._sessions:
                return candidate

    def _purge_expired(self, now: float) -> None:
        expired = [
            session_id
            for session_id, session in self._sessions.items()
            if now - session.last_used >= self.ttl_s
        ]
        for session_id in expired:
            self._sessions.pop(session_id, None)
