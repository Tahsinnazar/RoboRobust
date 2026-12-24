"""Shared pytest fixtures for robosuite tests."""

import gc

import pytest


@pytest.fixture(autouse=True)
def _collect_mujoco_memory():
    """Release native MuJoCo allocations between tests on memory-constrained hosts."""
    yield
    gc.collect()
