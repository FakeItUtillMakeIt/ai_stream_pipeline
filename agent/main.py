"""FastAPI application factory for the Sevnce AI Pipe assistant."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, nullcontext
from dataclasses import fields, replace
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import __version__
from .actions import ActionStore, router as actions_router
from .audit import AuditLogger
from .backend import BackendClient
from .chat import (
    CONCURRENCY_LIMIT,
    SessionLocks,
    SessionRateLimiter,
    error_response,
    router as chat_router,
)
from .config import AgentConfig, load_config
from .llm import LLMClient
from .sessions import SessionStore
from .tools import build_registry
from .tools.base import ToolRegistry

BACKEND_HEALTH_TIMEOUT_S = 2.0
PROBE_TIMEOUT_S = 10.0
#: Health retries a non-true startup probe after this many seconds. A successful
#: probe stays cached for the process lifetime.
TOOL_PROBE_RETRY_S = 30.0


def _llm_status(config: AgentConfig) -> str:
    return "configured" if config.llm_configured else "unconfigured"


def _make_llm_factory(
    llm: Any | None, config: AgentConfig
) -> Callable[[], Any]:
    """Resolve an injected LLM instance/factory, defaulting to one per request.

    A fresh :class:`LLMClient` per request keeps ``last_usage`` isolated even
    when requests run concurrently; the loop also reads per-turn usage when the
    client provides it.
    """

    if llm is None:
        return lambda: LLMClient(config)
    if isinstance(llm, type) or (
        callable(llm)
        and not hasattr(llm, "chat")
        and not hasattr(llm, "probe_tools")
    ):
        return llm
    if hasattr(llm, "chat") or hasattr(llm, "probe_tools"):
        return lambda: llm
    raise TypeError("llm must be an LLM client instance or a zero-arg factory")


async def _backend_status(backend: Any) -> str:
    """Probe the C++ backend's anonymous ``/health`` endpoint."""

    try:
        await asyncio.wait_for(
            backend.get_json(
                "/health", "", timeout_s=BACKEND_HEALTH_TIMEOUT_S
            ),
            timeout=BACKEND_HEALTH_TIMEOUT_S,
        )
    except Exception:
        return "unreachable"
    return "ok"


async def _probe_tool_calling(state: Any, llm_factory: Callable[[], Any]) -> None:
    """Publish the result and safe diagnostic together after the probe finishes."""
    try:
        llm = llm_factory()
        ok = bool(await asyncio.wait_for(llm.probe_tools(), timeout=PROBE_TIMEOUT_S))
        reason = llm.last_probe_error if isinstance(llm, LLMClient) else None
    except asyncio.TimeoutError:
        ok, reason = False, "timeout"
    except Exception:
        ok, reason = False, None
    state.tool_calling = ok
    state.tool_error = None if ok else (reason or "probe_failed")


async def _tool_calling_status(
    app: FastAPI, llm_factory: Callable[[], Any], config: AgentConfig
) -> bool | None:
    """Return the cached probe; retry non-true values on health, rate-limited.

    A startup probe can fail because the gateway is briefly unavailable, so a
    false/None result is retried by health at most once per
    :data:`TOOL_PROBE_RETRY_S`. A true result is authoritative and cached
    forever. The lock makes the retry single-flight across concurrent health
    requests; a request that loses the race serves the cached value.
    """

    if not config.llm_configured:
        return None
    state = app.state
    if state.tool_calling is True:
        return True

    now = time.monotonic()
    if now - state.tool_probe_at < TOOL_PROBE_RETRY_S:
        return state.tool_calling
    if state.tool_probe_lock.locked():
        return state.tool_calling

    async with state.tool_probe_lock:
        if state.tool_calling is True:
            return True
        now = time.monotonic()
        if now - state.tool_probe_at < TOOL_PROBE_RETRY_S:
            return state.tool_calling
        state.tool_probe_at = now
        await _probe_tool_calling(state, llm_factory)
        return state.tool_calling


def create_app(
    config: AgentConfig | None = None,
    *,
    backend: Any | None = None,
    llm: Any | None = None,
    sessions: SessionStore | None = None,
    registry: ToolRegistry | None = None,
    actions: Any | None = None,
    audit: Any | None = None,
    rate_limiter: SessionRateLimiter | None = None,
    concurrency: asyncio.Semaphore | None = None,
    **overrides: Any,
) -> FastAPI:
    """Create the agent app.

    ``config`` is normally built by :func:`agent.config.load_config`. Keyword
    arguments replace individual :class:`AgentConfig` fields so tests and later
    wiring can inject settings without touching the environment. Dependency
    overrides (``backend``, ``llm``, ``sessions``, ``registry``, ``actions``,
    ``audit``, ``rate_limiter``, ``concurrency``) let tests substitute fakes.
    Defaults are a per-request ``LLMClient``, a 30-minute ``SessionStore``, the
    full read+``request_*`` registry, a 120s ``ActionStore``, and a JSONL
    ``AuditLogger`` under ``config.audit_dir``. ``concurrency`` defaults to one
    app-wide ``Semaphore(4)``; everything except ``llm`` is used as-is, while
    ``llm`` may be an instance or a zero-argument factory called once per
    request.
    """

    if config is None:
        config = load_config()
    elif not isinstance(config, AgentConfig):
        raise TypeError("config must be an AgentConfig instance")

    if overrides:
        allowed = {field.name for field in fields(AgentConfig)}
        unknown = sorted(set(overrides) - allowed)
        if unknown:
            raise TypeError(
                "create_app() got unexpected config override(s): "
                + ", ".join(unknown)
            )
        config = replace(config, **overrides)

    owns_backend = backend is None
    backend = backend if backend is not None else BackendClient(config.backend_url)
    sessions = (
        sessions
        if sessions is not None
        else SessionStore(ttl_s=config.session_ttl_min * 60)
    )
    registry = registry if registry is not None else build_registry()
    actions = (
        actions
        if actions is not None
        else ActionStore(ttl_s=config.pending_ttl_s)
    )
    audit = (
        audit
        if audit is not None
        else AuditLogger(config.audit_dir, tz=config.tz)
    )
    rate_limiter = (
        rate_limiter if rate_limiter is not None else SessionRateLimiter()
    )
    concurrency = (
        concurrency
        if concurrency is not None
        else asyncio.Semaphore(CONCURRENCY_LIMIT)
    )
    llm_factory = _make_llm_factory(llm, config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Probe only when a model is configured; a failed probe is health data,
        # never a startup failure. Health retries a non-true result later.
        if config.llm_configured:
            app.state.tool_probe_at = time.monotonic()
            await _probe_tool_calling(app.state, llm_factory)
        async with backend.pooled() if owns_backend else nullcontext():
            yield

    app = FastAPI(
        title="Sevnce AI Pipe Agent",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.config = config
    app.state.backend = backend
    app.state.llm_factory = llm_factory
    app.state.sessions = sessions
    app.state.registry = registry
    app.state.actions = actions
    app.state.audit = audit
    app.state.rate_limiter = rate_limiter
    app.state.concurrency = concurrency
    app.state.session_locks = SessionLocks()
    app.state.tool_calling = None
    app.state.tool_error = None
    app.state.tool_probe_at = 0.0
    app.state.tool_probe_lock = asyncio.Lock()

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return error_response(400, "invalid_request", "请求参数不合法")

    @app.get("/agent/health")
    async def health() -> dict[str, Any]:
        # Build the response explicitly: never dump config, which holds secrets.
        return {
            "ok": True,
            "version": __version__,
            "enabled": config.enabled,
            "backend": await _backend_status(backend),
            "llm": _llm_status(config),
            "model": config.llm_model,
            "tool_calling": await _tool_calling_status(
                app, llm_factory, config
            ),
            **({"tool_error": app.state.tool_error} if app.state.tool_error else {}),
        }

    app.include_router(chat_router)
    app.include_router(actions_router)

    return app


app = create_app()
