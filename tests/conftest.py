"""Pytest configuration and fixtures."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def cache_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the default local store away from the real cache directory."""
    path = tmp_path / "default" / "runs.sqlite3"
    monkeypatch.setenv("OSR_CACHE_PATH", str(path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    return path


@pytest.fixture(autouse=True)
def no_server(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the integration tests use the server and the keys of the environment."""
    if request.path.name != "test_integration.py":
        monkeypatch.delenv("OSR_SERVER_URL", raising=False)
        monkeypatch.delenv("OSR_API_KEY", raising=False)
