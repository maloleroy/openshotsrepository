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
