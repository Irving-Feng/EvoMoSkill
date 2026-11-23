"""Shared isolation for the default no-model, no-simulator test suite."""
import pytest

from evomoskill import bench
from evomoskill.prompts import _CACHE


@pytest.fixture(autouse=True)
def reset_process_local_benchmark_state():
    """Prevent a failed test from leaking benchmark or prompt state."""
    bench.set_bench("alfworld")
    _CACHE.clear()
    yield
    bench.set_bench("alfworld")
    _CACHE.clear()
