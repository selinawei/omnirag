from pathlib import Path

import pytest

from omnirag.config import load_config
from omnirag.llm import reset_endpoint_health

FIXTURE_CONFIG = Path(__file__).parent / "fixtures" / "config.yaml"


@pytest.fixture(autouse=True)
def fresh_endpoint_health():
    """The endpoint "down" latch is process-wide: every test starts (and leaves) it empty."""
    reset_endpoint_health()
    yield
    reset_endpoint_health()


@pytest.fixture
def config_path():
    return FIXTURE_CONFIG


@pytest.fixture
def load(config_path):
    """load_config bound to the test fixture config (never configs/default.yaml)."""

    def _load(path=None, overrides=()):
        return load_config(path=path or config_path, overrides=list(overrides))

    return _load
