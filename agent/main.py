"""FastAPI application factory for the Sevnce AI Pipe assistant."""

from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

from fastapi import FastAPI

from . import __version__
from .config import AgentConfig, load_config


def _llm_status(config: AgentConfig) -> str:
    return "configured" if config.llm_configured else "unconfigured"


def create_app(config: AgentConfig | None = None, **overrides: Any) -> FastAPI:
    """Create the agent app.

    ``config`` is normally built by :func:`agent.config.load_config`. Keyword
    arguments replace individual :class:`AgentConfig` fields so tests and
    later wiring can inject settings without touching the environment.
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

    app = FastAPI(title="Sevnce AI Pipe Agent", version=__version__)
    app.state.config = config

    @app.get("/agent/health")
    def health() -> dict[str, Any]:
        # Build the response explicitly: never dump config, which holds secrets.
        return {
            "ok": True,
            "version": __version__,
            "enabled": config.enabled,
            "backend": "unknown",
            "llm": _llm_status(config),
            "model": config.llm_model,
            "tool_calling": None,
        }

    return app


app = create_app()
