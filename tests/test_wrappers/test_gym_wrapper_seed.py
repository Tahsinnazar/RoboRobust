"""Lightweight GymWrapper seeding tests that do not construct a MuJoCo renderer."""

import numpy as np
import pytest

from robosuite.wrappers.gym_wrapper import GymWrapper


class _Robot:
    robot_model = object()


class RandomizedEnv:
    reward_scale = 1.0
    use_object_obs = True
    use_camera_obs = False
    robots = [_Robot()]
    action_spec = (-np.ones(1), np.ones(1))

    def __init__(self, hard_reset, seed=7):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.hard_reset = hard_reset
        self.size = self.rng.uniform(0.02, 0.022, 3)
        self._camera_rngs = {}

    def reseed(self, seed):
        self.seed = seed
        self.rng.bit_generator.state = type(self.rng.bit_generator)(seed).state

    def reset(self):
        if self.hard_reset:
            self.size = self.rng.uniform(0.02, 0.022, 3)
        placement = self.rng.uniform(-0.1, 0.1, 3)
        robot_noise = self.rng.normal(size=2)
        return {
            "object-state": np.concatenate((self.size, placement, robot_noise)),
            "robot0_proprio-state": np.zeros(1),
        }

    def close(self):
        pass


@pytest.mark.parametrize("hard_reset", [False, True])
def test_seed_repeats_reset_and_preserves_rng(hard_reset):
    env = RandomizedEnv(hard_reset)
    wrapped = GymWrapper(env)
    rng = env.rng
    first, info = wrapped.reset(seed=123)
    second, _ = wrapped.reset(seed=123)
    np.testing.assert_array_equal(first, second)
    assert info == {}
    assert env.rng is rng
    assert wrapped.np_random is rng


def test_rejects_noninteger_seed():
    wrapped = GymWrapper(RandomizedEnv(False))
    with pytest.raises(TypeError, match="Seed must be an integer"):
        wrapped.reset(seed="123")
    with pytest.raises(TypeError, match="Seed must be an integer"):
        wrapped.reset(seed=True)


def test_reset_seed_does_not_mutate_global_numpy_rng():
    wrapped = GymWrapper(RandomizedEnv(False))
    np.random.seed(2024)
    expected = np.random.random(4)
    np.random.seed(2024)
    wrapped.reset(seed=77)
    np.testing.assert_array_equal(np.random.random(4), expected)
