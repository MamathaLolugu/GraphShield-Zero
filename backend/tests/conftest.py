"""
pytest configuration for GraphShield-Zero backend tests.
"""
import pytest

# Configure pytest-asyncio to auto mode so all async test functions
# are automatically treated as asyncio coroutines.
# This removes the need to add @pytest.mark.asyncio to every test.


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "asyncio: mark test as async (handled by pytest-asyncio)"
    )


# ── Asyncio mode ──────────────────────────────────────────────────────────────
# Set asyncio_mode = "auto" so all async def test_ functions are async tests
# without needing the decorator.
# This is configured in pytest.ini / pyproject.toml alternatively.
