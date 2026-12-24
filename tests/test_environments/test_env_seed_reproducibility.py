"""
Cross-process and reset reproducibility tests for environment seeding.

See issue #835: construction-time object sizes must follow a controllable seed.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import robosuite as suite
from robosuite.wrappers.gym_wrapper import GymWrapper


def make_lift(**kwargs):
    defaults = dict(
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    defaults.update(kwargs)
    return suite.make("Lift", **defaults)


def _xml_for_lift(**kwargs):
    env = make_lift(**kwargs)
    try:
        return env.sim.model.get_xml()
    finally:
        env.close()


def _cube_size_for_lift(**kwargs):
    env = make_lift(**kwargs)
    try:
        return env.cube.size.copy()
    finally:
        env.close()


def _subprocess_env(**overrides):
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    env.update(overrides)
    return env


def test_unseeded_env_follows_global_numpy_seed():
    np.random.seed(42)
    xml1 = _xml_for_lift()
    np.random.seed(42)
    xml2 = _xml_for_lift()
    assert xml1 == xml2


def test_explicit_seed_still_deterministic():
    xml1 = _xml_for_lift(seed=7)
    xml2 = _xml_for_lift(seed=7)
    assert xml1 == xml2


def test_different_global_seeds_give_different_object_sizes():
    np.random.seed(1)
    size1 = _cube_size_for_lift()
    np.random.seed(2)
    size2 = _cube_size_for_lift()
    assert not np.array_equal(size1, size2)


def test_camera_rng_is_independent_of_physics_rng():
    env = make_lift(seed=11)
    try:
        physics_state = env.rng.bit_generator.state
        cam_a = env.get_camera_rng("agentview")
        cam_b = env.get_camera_rng("robot0_eye_in_hand")
        draw_a = cam_a.random(4)
        draw_b = cam_b.random(4)
        assert env.rng.bit_generator.state == physics_state
        assert not np.array_equal(draw_a, draw_b)
        env.reseed(11)
        np.testing.assert_array_equal(env.get_camera_rng("agentview").random(4), draw_a)
    finally:
        env.close()


@pytest.mark.parametrize("hard_reset", [False, True])
def test_gym_wrapper_reset_seed_repeats_state(hard_reset):
    env = make_lift(seed=7, hard_reset=hard_reset, initialization_noise={"magnitude": 0.02, "type": "gaussian"})
    try:
        assert env.placement_initializer.rng is env.rng
        wrapped = GymWrapper(env, flatten_obs=False)
        try:
            rng = env.rng
            first, _ = wrapped.reset(seed=123)
            first_qpos = env.sim.data.qpos.copy()
            first_size = env.sim.model.geom_size.copy()
            first_camera = env.get_camera_rng("agentview").random(4).copy()
            second, _ = wrapped.reset(seed=123)
            np.testing.assert_array_equal(first["robot0_proprio-state"], second["robot0_proprio-state"])
            np.testing.assert_array_equal(first_qpos, env.sim.data.qpos)
            np.testing.assert_array_equal(first_size, env.sim.model.geom_size)
            np.testing.assert_array_equal(first_camera, env.get_camera_rng("agentview").random(4))
            assert env.rng is rng
            assert env.placement_initializer.rng is rng
            continued, _ = wrapped.reset()
            assert not np.array_equal(first_qpos, env.sim.data.qpos) or not np.array_equal(
                first["robot0_proprio-state"], continued["robot0_proprio-state"]
            )
        finally:
            wrapped.close()
    finally:
        env.close()


@pytest.mark.parametrize("hard_reset", [False, True])
def test_mujoco_env_direct_reset_seed_repeats_state(hard_reset):
    env = make_lift(seed=7, hard_reset=hard_reset, initialization_noise={"magnitude": 0.02, "type": "gaussian"})
    try:
        rng = env.rng
        first = env.reset(seed=321)
        first_qpos = env.sim.data.qpos.copy()
        first_size = env.sim.model.geom_size.copy()
        second = env.reset(seed=321)
        np.testing.assert_array_equal(
            first["robot0_proprio-state"], second["robot0_proprio-state"]
        )
        np.testing.assert_array_equal(first_qpos, env.sim.data.qpos)
        np.testing.assert_array_equal(first_size, env.sim.model.geom_size)
        assert env.rng is rng
        assert env.placement_initializer.rng is rng
        with pytest.raises(TypeError, match="Seed must be an integer"):
            env.reset(seed="321")
        with pytest.raises(TypeError, match="Seed must be an integer"):
            env.reset(seed=True)
    finally:
        env.close()


def test_gym_wrapper_real_env_does_not_mutate_global_numpy_rng():
    env = make_lift(seed=7, hard_reset=False)
    wrapped = GymWrapper(env)
    try:
        np.random.seed(999)
        expected = np.random.random(5)
        np.random.seed(999)
        wrapped.reset(seed=55)
        np.testing.assert_array_equal(np.random.random(5), expected)
    finally:
        wrapped.close()


class _VectorRobot:
    robot_model = object()


class _VectorEnv:
    """Minimal robosuite-like environment for exercising SyncVectorEnv seeding."""

    reward_scale = 1.0
    use_object_obs = True
    use_camera_obs = False
    robots = [_VectorRobot()]
    action_spec = (-np.ones(1), np.ones(1))

    def __init__(self, seed):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed):
        self.seed = seed
        self.rng.bit_generator.state = type(self.rng.bit_generator)(seed).state

    def reset(self):
        return {
            "object-state": self.rng.uniform(-0.1, 0.1, 3),
            "robot0_proprio-state": np.zeros(1),
        }

    def close(self):
        pass


def test_sync_vector_env_seeded_reset_is_reproducible():
    from gymnasium.vector import SyncVectorEnv

    vec = SyncVectorEnv(
        [
            (lambda idx=idx: GymWrapper(_VectorEnv(seed=100 + idx)))
            for idx in range(2)
        ]
    )
    try:
        first, _ = vec.reset(seed=77)
        second, _ = vec.reset(seed=77)
        np.testing.assert_array_equal(first, second)
        different, _ = vec.reset(seed=78)
        assert not np.array_equal(first, different)
    finally:
        vec.close()


def test_camera_rng_outputs_match_across_processes_and_hash_seeds(tmp_path):
    script = r"""
import json, sys
from pathlib import Path
import numpy as np
import robosuite as suite
env = suite.make("Lift", robots="Panda", seed=7, has_renderer=False,
                 has_offscreen_renderer=False, use_camera_obs=False)
try:
    draws = env.get_camera_rng("agentview").random(8).tolist()
    draws_b = env.get_camera_rng("robot0_eye_in_hand").random(8).tolist()
    Path(sys.argv[1]).write_text(json.dumps({"agentview": draws, "eye": draws_b}))
finally:
    env.close()
"""
    outputs = []
    for hash_seed in ("1", "2"):
        path = tmp_path / "camera-{}.json".format(hash_seed)
        env = _subprocess_env(PYTHONHASHSEED=hash_seed)
        completed = subprocess.run(
            [sys.executable, "-c", script, str(path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=90,
            env=env,
        )
        assert completed.returncode == 0, completed.stderr
        outputs.append(json.loads(path.read_text()))
    assert outputs[0] == outputs[1]
    assert outputs[0]["agentview"] != outputs[0]["eye"]


def test_parallel_envs_with_distinct_seeds_diverge():
    env_a = make_lift(seed=1, hard_reset=False)
    try:
        env_a.reset()
        qpos_a = env_a.sim.data.qpos.copy()
    finally:
        env_a.close()
    env_b = make_lift(seed=2, hard_reset=False)
    try:
        env_b.reset()
        qpos_b = env_b.sim.data.qpos.copy()
    finally:
        env_b.close()
    assert not np.array_equal(qpos_a, qpos_b)


def _run_isolated(script):
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
        env=_subprocess_env(),
    )
    assert completed.returncode == 0, completed.stderr


def test_close_releases_memory_for_a_new_environment():
    _run_isolated(
        """
import robosuite as suite
kwargs = dict(robots="Panda", has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
env1 = suite.make("Lift", seed=0, **kwargs)
env1.reset()
env1.close()
# Keep the closed env alive: leftover MuJoCo views previously blocked the next hard reset.
env2 = suite.make("Lift", seed=1, **kwargs)
env2.reset()
assert env2.sim.model.ngeom > 0
env2.close()
"""
    )


def test_repeated_hard_resets_do_not_exhaust_memory():
    _run_isolated(
        """
import robosuite as suite
env = suite.make("Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=False,
                 use_camera_obs=False, seed=3, hard_reset=True)
for _ in range(6):
    env.reset()
assert env.sim is not None and env.sim.model.ngeom > 0
env.close()
"""
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_seed_reproduces_across_fresh_interpreters(tmp_path, explicit):
    script = r"""
import json, sys
from pathlib import Path
import numpy as np
import robosuite as suite
np.random.seed(int(sys.argv[2]))
kwargs = {"seed": 7} if sys.argv[3] == "explicit" else {}
env = suite.make("Lift", robots="Panda", has_renderer=False,
                 has_offscreen_renderer=False, use_camera_obs=False, **kwargs)
try:
    states = []
    for _ in range(2):
        env.reset()
        states.append({"qpos": env.sim.data.qpos.tolist(),
                       "geom_size": env.sim.model.geom_size.tolist(),
                       "body_mass": env.sim.model.body_mass.tolist()})
    Path(sys.argv[1]).write_text(json.dumps(states))
finally:
    env.close()
"""
    results = []
    for index, global_seed in enumerate([42, 99 if explicit else 42, 43]):
        path = tmp_path / "state-{}.json".format(index)
        completed = subprocess.run(
            [sys.executable, "-c", script, str(path), str(global_seed), "explicit" if explicit else "implicit"],
            check=False,
            capture_output=True,
            text=True,
            timeout=90,
            env=_subprocess_env(),
        )
        assert completed.returncode == 0, completed.stderr
        results.append(json.loads(path.read_text()))
    assert results[0] == results[1]
    if explicit:
        assert results[0] == results[2]
    else:
        assert results[0] != results[2]
