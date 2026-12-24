"""Tests for reproducible RNG fallbacks when callers do not pass a seed."""

import numpy as np
import pytest

from robosuite.models.arenas.wipe_arena import WipeArena
from robosuite.models.objects.composite.hammer import HammerObject
from robosuite.utils.mjcf_utils import get_size
from robosuite.utils.placement_samplers import UniformRandomSampler
from robosuite.utils.random_utils import resolve_rng, seed_from_global_rng


def test_resolve_rng_prefers_existing_generator_or_seed():
    rng = np.random.default_rng(0)
    assert resolve_rng(rng=rng) is rng
    a = resolve_rng(seed=4)
    b = resolve_rng(seed=4)
    assert np.array_equal(a.random(5), b.random(5))
    with pytest.raises(ValueError):
        resolve_rng(rng=rng, seed=4)


def test_resolve_rng_without_seed_follows_global_numpy_rng():
    np.random.seed(1234)
    a = resolve_rng().random(6)
    np.random.seed(1234)
    b = resolve_rng().random(6)
    np.testing.assert_array_equal(a, b)
    np.random.seed(1235)
    assert not np.array_equal(a, resolve_rng().random(6))


def test_seed_from_global_rng_validates_bits():
    with pytest.raises(ValueError):
        seed_from_global_rng(0)
    with pytest.raises(ValueError):
        seed_from_global_rng(True)


def test_get_size_default_rng_follows_global_seed():
    np.random.seed(20)
    first = get_size(None, None, None, [1.0, 2.0], [0.1, 0.2])
    np.random.seed(20)
    second = get_size(None, None, None, [1.0, 2.0], [0.1, 0.2])
    np.testing.assert_array_equal(first, second)
    np.random.seed(21)
    assert not np.array_equal(first, get_size(None, None, None, [1.0, 2.0], [0.1, 0.2]))


def test_placement_sampler_default_rng_follows_global_seed():
    np.random.seed(30)
    sampler_a = UniformRandomSampler(name="test", x_range=[-0.1, 0.1], y_range=[-0.1, 0.1])
    draws_a = sampler_a.rng.random(5)
    np.random.seed(30)
    sampler_b = UniformRandomSampler(name="test", x_range=[-0.1, 0.1], y_range=[-0.1, 0.1])
    draws_b = sampler_b.rng.random(5)
    np.testing.assert_array_equal(draws_a, draws_b)
    np.random.seed(31)
    assert not np.array_equal(draws_a, UniformRandomSampler(name="test").rng.random(5))


def test_hammer_object_default_rng_follows_global_seed():
    np.random.seed(40)
    first = HammerObject(name="hammer")
    np.random.seed(40)
    second = HammerObject(name="hammer")
    assert first.handle_radius == second.handle_radius
    assert first.handle_length == second.handle_length
    np.random.seed(41)
    third = HammerObject(name="hammer")
    assert (first.handle_radius, first.handle_length) != (
        third.handle_radius,
        third.handle_length,
    )


def test_wipe_arena_default_rng_follows_global_seed():
    np.random.seed(50)
    first = WipeArena()
    np.random.seed(50)
    second = WipeArena()
    np.random.seed(51)
    third = WipeArena()
    assert first.direction == second.direction
    assert first.markers[0].get_obj().attrib["pos"] == second.markers[0].get_obj().attrib["pos"]
    assert first.direction != third.direction
