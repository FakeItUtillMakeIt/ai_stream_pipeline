"""Tests for the agent service health endpoint and environment config."""

from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from agent import main as main_module
from agent.backend import BackendError
from agent.config import AgentConfig, load_config
from agent.llm import LLMClient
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


class FakeHealthBackend:
    """Backend /health stub that records calls and can fail."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def get_json(
        self,
        path: str,
        token: str,
        params: dict | None = None,
        timeout_s: float | None = None,
    ) -> dict:
        self.calls.append(
            {"path": path, "token": token, "params": params, "timeout_s": timeout_s}
        )
        if self.error is not None:
            raise self.error
        return {"status": "healthy"}


class FakeProbeLLM:
    """LLM stub with a controllable ``probe_tools`` result."""

    def __init__(
        self,
        result: bool = True,
        error: BaseException | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.probe_calls = 0

    async def probe_tools(self) -> bool:
        self.probe_calls += 1
        if self.error is not None:
            raise self.error
        return self.result


def make_app(
    config: AgentConfig | None = None,
    *,
    backend: FakeHealthBackend | None = None,
    llm: FakeProbeLLM | None = None,
    **overrides: Any,
):
    return create_app(
        config if config is not None else make_config(),
        backend=backend if backend is not None else FakeHealthBackend(),
        llm=llm if llm is not None else FakeProbeLLM(),
        **overrides,
    )


def health_body(app) -> dict:
    with TestClient(app) as client:
        response = client.get("/agent/health")
    assert response.status_code == 200
    return response.json()


def test_health_returns_exact_contract() -> None:
    body = health_body(make_app())

    assert body == {
        "ok": True,
        "version": "0.1.0",
        "enabled": True,
        "backend": "ok",
        "llm": "configured",
        "model": "tool-capable-test-model",
        "tool_calling": True,
    }


def test_health_never_exposes_api_key_or_tokens() -> None:
    with TestClient(make_app()) as client:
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
    body = health_body(make_app(config))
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

    body = health_body(make_app(config))
    assert body["llm"] == "unconfigured"
    assert body["tool_calling"] is None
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
    app = make_app(enabled=False, llm_model="override-model")
    body = health_body(app)

    assert body["enabled"] is False
    assert body["model"] == "override-model"


def test_create_app_rejects_unknown_override() -> None:
    with pytest.raises(TypeError, match="not_a_setting"):
        create_app(
            make_config(),
            backend=FakeHealthBackend(),
            llm=FakeProbeLLM(),
            not_a_setting=True,
        )


def test_create_app_without_config_reads_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENT_LLM_BASE_URL", CONFIGURED_ENV["AGENT_LLM_BASE_URL"])
    monkeypatch.setenv("AGENT_LLM_API_KEY", SECRET)
    monkeypatch.setenv("AGENT_LLM_MODEL", CONFIGURED_ENV["AGENT_LLM_MODEL"])

    body = health_body(
        create_app(backend=FakeHealthBackend(), llm=FakeProbeLLM())
    )

    assert body["llm"] == "configured"
    assert body["model"] == CONFIGURED_ENV["AGENT_LLM_MODEL"]


def test_health_reports_backend_reachability_from_anonymous_health() -> None:
    backend = FakeHealthBackend()
    body = health_body(make_app(backend=backend))

    assert body["backend"] == "ok"
    assert backend.calls == [
        {"path": "/health", "token": "", "params": None, "timeout_s": 2.0}
    ]


def test_health_reports_backend_unreachable_without_failing() -> None:
    backend = FakeHealthBackend(
        BackendError(503, "backend_unreachable", "backend request failed")
    )

    body = health_body(make_app(backend=backend))

    assert body["ok"] is True
    assert body["backend"] == "unreachable"
    assert body["tool_calling"] is True


def test_health_rate_limits_reprobe_of_a_false_result() -> None:
    llm = FakeProbeLLM(result=False)
    app = make_app(llm=llm)

    with TestClient(app) as client:
        first = client.get("/agent/health")
        # Inside the retry window the cached false is served, not re-probed.
        llm.result = True
        second = client.get("/agent/health")

    assert first.status_code == second.status_code == 200
    assert first.json()["tool_calling"] is False
    assert second.json()["tool_calling"] is False
    assert llm.probe_calls == 1


def test_health_recovers_from_false_to_true_after_the_retry_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main_module, "TOOL_PROBE_RETRY_S", 0.0)
    llm = FakeProbeLLM(result=False)
    app = make_app(llm=llm)

    with TestClient(app) as client:
        first = client.get("/agent/health")
        assert first.json()["tool_calling"] is False
        assert llm.probe_calls == 2  # startup + first health retry

        llm.result = True
        recovered = client.get("/agent/health")
        assert recovered.json()["tool_calling"] is True
        assert llm.probe_calls == 3

        # A true result stays cached even if the gateway later reports false.
        llm.result = False
        cached = client.get("/agent/health")
        assert cached.json()["tool_calling"] is True
        assert llm.probe_calls == 3


def test_health_probe_failure_does_not_block_health() -> None:
    llm = FakeProbeLLM(error=RuntimeError("probe exploded"))

    body = health_body(make_app(llm=llm))

    assert body["ok"] is True
    assert body["tool_calling"] is False
    assert body["backend"] == "ok"
    assert llm.probe_calls == 1


def test_health_skips_the_probe_when_llm_is_unconfigured() -> None:
    config = make_config(llm_api_key="")
    llm = FakeProbeLLM(result=True)

    body = health_body(make_app(config, llm=llm))

    assert body["llm"] == "unconfigured"
    assert body["tool_calling"] is None
    assert llm.probe_calls == 0


@pytest.mark.parametrize("status, category", [
    (400, "http_400"), (401, "http_401"), (404, "http_404"), (429, "http_429"),
    (503, "gateway_error"), (200, "bad_response"),
])
def test_probe_failure_reports_only_safe_category_and_clears_on_recovery(
    status: int, category: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = iter([
        httpx.Response(status, json={"error": f"internal info {SECRET}"}),
        httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}),
    ])
    config = make_config()
    llm = LLMClient(config, transport=httpx.MockTransport(lambda request: next(replies)))
    app = create_app(config, backend=FakeHealthBackend(), llm=llm)
    with TestClient(app) as client:
        result = client.get("/agent/health")
        assert result.json()["tool_calling"] is False
        assert result.json()["tool_error"] == category
        assert SECRET not in result.text and "internal info" not in result.text
        monkeypatch.setattr(main_module, "TOOL_PROBE_RETRY_S", 0.0)
        healthy = client.get("/agent/health").json()
        assert healthy["tool_calling"] is True
        assert "tool_error" not in healthy


def test_timeout_is_distinct_from_unsupported_tools() -> None:
    body = health_body(make_app(llm=FakeProbeLLM(error=TimeoutError(SECRET))))
    assert body["tool_error"] == "timeout"
    assert SECRET not in str(body)
