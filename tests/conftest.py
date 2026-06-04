"""
conftest.py — Shared pytest configuration.
"""
import os
import pytest

# Default test env vars (test_api.py overrides DATABASE_URL per-session)
os.environ.setdefault("POS_CSV_PATH", "tests/fixtures/pos_sample.csv")
os.environ.setdefault("STORE_LAYOUT_PATH", "configs/store_layout.json")


@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"
