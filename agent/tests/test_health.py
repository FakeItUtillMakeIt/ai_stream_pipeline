"""Tests for the agent service health endpoint and environment config."""

import pytest
from fastapi.testclient import TestClient

from agent.config import AgentConfig, load_config
from agent.main import create_app

SECRET = "sk-test-DO-NOT-LEAK-0123456789"

CONFIGURED_ENV = {
    "AGENT_LLM_BASE_URL": "https://llm.example.test/v1",
    "AGENT_LLM_API_KEY": SECRET,
    "AGENT_LLM_MODEL": "tool-capable-test-model",
}


def make_config(**overrides) -> AgentConfig:
    values = {
        "backend_url": "http://127.0.0.1:8080",
        "llm_base_url": CONFIGURED_ENV["AGENT_LLM_BASE_URL"],
        "llm_api_key": CONFIGURED_ENV["AGENT_LLM_API_KEY"],
        "llm_model": CONFIGURED_ENV["AGENT_LLM_MODEL"],
    }
    values.update(overrides)
    return AgentConfig(**values)


def health_body(app) -> dict:
    with TestClient(app) as client:
        response = client.get("/agent/health")
    assert response.status_code == 200
    return response.json()


def test_health_returns_exact_contract() -> None:
    body = health_body(create_app(make_config()))

    assert body == {
        "ok": True,
        "version": "0.1.0",
        "enabled": True,
        "backend": "unknown",
        "llm": "configured",
        "model": "tool-capable-test-model",
        "tool_calling": None,
    }


def test_health_never_exposes_api_key_or_tokens() -> None:
    with TestClient(create_app(make_config())) as client:
        response = client.get("/agent/health")

    assert response.status_code == 200
    assert SECRET not in response.text
    lowered = response.text.lower()
    for forbidden in ("api_key", "apikey", "token", "authorization", "bearer"):
        assert forbidden not in lowered


def test_agent_config_repr_does_not_expose_api_key() -> None:
    assert SECRET not in repr(make_config())


def test_agent_disabled_via_env() -> None:
    config = load_config({**CONFIGURED_ENV, "AGENT_ENABLED": "0"})

    assert config.enabled is False
    body = health_body(create_app(config))
    assert body["enabled"] is False
    assert body["ok"] is True


@pytest.mark.parametrize(
    "missing",
    ["AGENT_LLM_BASE_URL", "AGENT_LLM_API_KEY", "AGENT_LLM_MODEL"],
)
def test_llm_unconfigured_when_required_setting_missing(missing: str) -> None:
    env = {key: value for key, value in CONFIGURED_ENV.items() if key != missing}
    config = load_config(env)

    assert getattr(config, {
        "AGENT_LLM_BASE_URL": "llm_base_url",
        "AGENT_LLM_API_KEY": "llm_api_key",
        "AGENT_LLM_MODEL": "llm_model",
    }[missing]) == ""

    body = health_body(create_app(config))
    assert body["llm"] == "unconfigured"
    assert body["enabled"] is True


def test_load_config_defaults() -> None:
    config = load_config({})

    assert config.backend_url == "http://127.0.0.1:8080"
    assert config.llm_base_url == ""
    assert config.llm_api_key == ""
    assert config.llm_model == ""
    assert config.tz == "Asia/Shanghai"
    assert config.session_ttl_min == 30
    assert config.pending_ttl_s == 120
    assert config.audit_dir == "./agent_state"
    assert config.enabled is True
    assert config.max_tool_calls == 8
    assert config.max_model_turns == 10
    assert config.llm_timeout_s == 60.0
    assert config.max_tokens == 800


def test_load_config_parses_all_env_values() -> None:
    config = load_config(
        {
            "AGENT_BACKEND_URL": "http://backend.example.test:18080",
            "AGENT_LLM_BASE_URL": "https://llm.example.test/v1",
            "AGENT_LLM_API_KEY": SECRET,
            "AGENT_LLM_MODEL": "model-x",
            "AGENT_TZ": "UTC",
            "AGENT_SESSION_TTL_MIN": "45",
            "AGENT_PENDING_TTL_S": "90",
            "AGENT_AUDIT_DIR": "/var/lib/agent_state",
            "AGENT_ENABLED": "false",
            "AGENT_MAX_TOOL_CALLS": "4",
            "AGENT_MAX_MODEL_TURNS": "6",
            "AGENT_LLM_TIMEOUT_S": "12.5",
            "AGENT_LLM_MAX_TOKENS": "400",
        }
    )

    assert config == AgentConfig(
        backend_url="http://backend.example.test:18080",
        llm_base_url="https://llm.example.test/v1",
        llm_api_key=SECRET,
        llm_model="model-x",
        tz="UTC",
        session_ttl_min=45,
        pending_ttl_s=90,
        audit_dir="/var/lib/agent_state",
        enabled=False,
        max_tool_calls=4,
        max_model_turns=6,
        llm_timeout_s=12.5,
        max_tokens=400,
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AGENT_ENABLED", "maybe"),
        ("AGENT_SESSION_TTL_MIN", "not-a-number"),
        ("AGENT_LLM_TIMEOUT_S", "0"),
        ("AGENT_MAX_TOOL_CALLS", "-1"),
    ],
)
def test_load_config_rejects_invalid_values(name: str, value: str) -> None:
    with pytest.raises(ValueError, match=name):
        load_config({name: value})


def test_create_app_overrides_config_values() -> None:
    app = create_app(make_config(), enabled=False, llm_model="override-model")
    body = health_body(app)

    assert body["enabled"] is False
    assert body["model"] == "override-model"


def test_create_app_rejects_unknown_override() -> None:
    with pytest.raises(TypeError, match="not_a_setting"):
        create_app(make_config(), not_a_setting=True)


def test_create_app_without_config_reads_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENT_LLM_BASE_URL", CONFIGURED_ENV["AGENT_LLM_BASE_URL"])
    monkeypatch.setenv("AGENT_LLM_API_KEY", SECRET)
    monkeypatch.setenv("AGENT_LLM_MODEL", CONFIGURED_ENV["AGENT_LLM_MODEL"])

    body = health_body(create_app())

    assert body["llm"] == "configured"
    assert body["model"] == CONFIGURED_ENV["AGENT_LLM_MODEL"]
