"""Shared pytest fixtures for the agent service tests."""

import os

import pytest


@pytest.fixture(autouse=True)
def clean_agent_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ambient AGENT_* variables from leaking into tests."""

    for name in list(os.environ):
        if name.startswith("AGENT_"):
            monkeypatch.delenv(name, raising=False)
