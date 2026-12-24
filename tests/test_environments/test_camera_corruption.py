"""Integration tests for camera corruption on a rendered Lift environment."""

import numpy as np
import pytest

import robosuite as suite
from robosuite.utils.observables import NO_CORRUPTION


def _make_env(seed=0):
    return suite.make(
        "Lift",
        robots="Panda",
        seed=seed,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names="agentview",
        camera_heights=64,
        camera_widths=64,
        hard_reset=False,
    )


def test_default_camera_obs_remain_uncorrupted_uint8():
    env = _make_env(seed=0)
    try:
        obs = env.reset()
        image = obs["agentview_image"]
        assert image.shape == (64, 64, 3)
        assert image.dtype == np.uint8
    finally:
        env.close()


def test_camera_corruption_changes_image_but_keeps_contract():
    env = _make_env(seed=1)
    try:
        clean = env.reset()["agentview_image"].copy()
        env.set_camera_corruption(["gaussian_noise", "occlusion", "low_light"], severity=3, temporal=True)
        corrupted = env.reset()["agentview_image"]
        assert corrupted.shape == clean.shape
        assert corrupted.dtype == clean.dtype
        assert not np.array_equal(corrupted, clean)
        env.set_camera_corruption(None)
        restored = env.reset()["agentview_image"]
        assert restored.shape == clean.shape
        assert restored.dtype == np.uint8
    finally:
        env.close()


def test_camera_corruption_reproducible_for_same_seed():
    images = []
    for _ in range(2):
        env = _make_env(seed=5)
        try:
            env.reset()
            env.set_camera_corruption(["salt_pepper", "jpeg"], severity=2, temporal=True)
            images.append(env.reset()["agentview_image"].copy())
        finally:
            env.close()
    np.testing.assert_array_equal(images[0], images[1])


def test_camera_selection_accepts_string_and_reset_seed_replays_corruption():
    env = _make_env(seed=9)
    try:
        env.reset()
        env.set_camera_corruption(
            ["gaussian_noise", "occlusion"], severity=2, temporal=True, cameras="agentview"
        )
        first = env.reset(seed=44)["agentview_image"].copy()
        second = env.reset(seed=44)["agentview_image"].copy()
        np.testing.assert_array_equal(first, second)
        env.set_camera_corruption(None, cameras="agentview_image")
        clean = env.reset(seed=44)["agentview_image"].copy()
        assert not np.array_equal(first, clean)
    finally:
        env.close()


def test_unknown_or_unselected_camera_does_not_corrupt_agentview():
    env = _make_env(seed=3)
    try:
        env.reset()
        corrupter = env._observables["agentview_image"]._corrupter
        assert corrupter is NO_CORRUPTION
        env.set_camera_corruption(["gaussian_noise"], severity=3, cameras="nonexistent")
        assert env._observables["agentview_image"]._corrupter is corrupter
        env.set_camera_corruption(["gaussian_noise"], severity=3, cameras=["other_camera"])
        assert env._observables["agentview_image"]._corrupter is corrupter
    finally:
        env.close()
