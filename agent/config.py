"""Configuration for the Sevnce AI Pipe assistant service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping

DEFAULT_BACKEND_URL = "http://127.0.0.1:8080"
DEFAULT_AUDIT_DIR = "./agent_state"
DEFAULT_TZ = "Asia/Shanghai"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class AgentConfig:
    """Runtime configuration, loaded from ``AGENT_*`` environment variables."""

    backend_url: str
    llm_base_url: str
    llm_api_key: str = field(repr=False)
    llm_model: str
    tz: str = DEFAULT_TZ
    session_ttl_min: int = 30
    pending_ttl_s: int = 120
    audit_dir: str = DEFAULT_AUDIT_DIR
    enabled: bool = True
    max_tool_calls: int = 8
    max_model_turns: int = 10
    llm_timeout_s: float = 60.0
    max_tokens: int = 800

    @property
    def llm_configured(self) -> bool:
        """True only when a base URL, API key, and model are all provided."""

        return bool(self.llm_base_url and self.llm_api_key and self.llm_model)


def _text(env: Mapping[str, str], name: str, default: str = "") -> str:
    value = env.get(name)
    if value is None:
        return default
    return value.strip()


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None:
        return default
    try:
        value = int(raw.strip())
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None:
        return default
    try:
        value = float(raw.strip())
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def _bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(
        f"{name} must be a boolean (0/1, true/false, yes/no, on/off), got {raw!r}"
    )


def load_config(env: Mapping[str, str] | None = None) -> AgentConfig:
    """Build an :class:`AgentConfig` from ``env`` (defaults to ``os.environ``)."""

    source = os.environ if env is None else env
    return AgentConfig(
        backend_url=_text(source, "AGENT_BACKEND_URL", DEFAULT_BACKEND_URL)
        or DEFAULT_BACKEND_URL,
        llm_base_url=_text(source, "AGENT_LLM_BASE_URL"),
        llm_api_key=_text(source, "AGENT_LLM_API_KEY"),
        llm_model=_text(source, "AGENT_LLM_MODEL"),
        tz=_text(source, "AGENT_TZ", DEFAULT_TZ) or DEFAULT_TZ,
        session_ttl_min=_int(source, "AGENT_SESSION_TTL_MIN", 30),
        pending_ttl_s=_int(source, "AGENT_PENDING_TTL_S", 120),
        audit_dir=_text(source, "AGENT_AUDIT_DIR", DEFAULT_AUDIT_DIR) or DEFAULT_AUDIT_DIR,
        enabled=_bool(source, "AGENT_ENABLED", True),
        max_tool_calls=_int(source, "AGENT_MAX_TOOL_CALLS", 8),
        max_model_turns=_int(source, "AGENT_MAX_MODEL_TURNS", 10),
        llm_timeout_s=_float(source, "AGENT_LLM_TIMEOUT_S", 60.0),
        max_tokens=_int(source, "AGENT_LLM_MAX_TOKENS", 800),
    )
