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
