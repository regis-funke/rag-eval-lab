import sys
from pathlib import Path

import pytest

# The modules under src/ import each other by bare name (see the sys.path line
# at the top of each); tests do the same.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.fixture
def anyio_backend():
    # anyio ships with the MCP SDK; its pytest plugin runs the async tests
    # without adding pytest-asyncio as a dependency.
    return "asyncio"


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    # A local .env with Langfuse keys would otherwise send every fake run to the
    # tracing backend. Tests must not reach the network, keys or not.
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
