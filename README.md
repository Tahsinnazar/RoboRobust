# Robotic Manipulation Using Reinforcement Learning

**Author:** Muhammad Tahseen Nazar<br>BS Artificial Intelligence<br>FAST-NUCES, Multan Campus

A research extension of [robosuite](https://robosuite.ai/) focused on visual robustness, reproducible seeding, and state-based Panda manipulation experiments. The extension addresses camera image corruption (#825), cross-process and reset reproducibility (#835), native memory cleanup, and a Panda Lift reinforcement-learning workflow built with Stable-Baselines3 SAC.

[**[robosuite Homepage]**](https://robosuite.ai/) &ensp; [**[White Paper]**](https://arxiv.org/abs/2009.12293) &ensp; [**[Documentation]**](https://robosuite.ai/docs/overview.html) &ensp; [**[ARISE Initiative]**](https://github.com/ARISE-Initiative/robosuite)

---

## Overview

This repository keeps the upstream robosuite v1.5.2 codebase, Git history, license, and credits, and adds:

- **Camera corruption utilities** for visual-robustness experiments, including Gaussian noise, salt-and-pepper noise, partial and persistent occlusion, motion blur, low light, JPEG compression, and composite/temporal pipelines with severity levels 1-5.
- **Deterministic seeding and RNG control** for environment construction, object sizes, placement samplers, robot initialization noise, hard/soft resets, `GymWrapper`, and vectorized environments, with independent per-camera RNG streams.
- **Native memory cleanup** on `close()` and hard resets so repeated environment creation/reset cycles release MuJoCo references and compiled robot models.
- **Panda Lift experiments** using simulator-state observations, including an imitation-warm-started SAC trainer (`panda_motion.py`), a standalone SAC baseline (`panda_rl.py`), live viewers, and a dashboard helper.

## Installation

Use the local virtual environment shown in the commands below (the repository's `.venv` is intentionally ignored by Git):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip install torch stable-baselines3 gymnasium
```

Install PyTorch with the CPU/CUDA command appropriate for your platform. The optional whole-body IK dependency is available as an extra:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[mink]"
```

`mink==0.0.5` is optional and only needed for the GR1 whole-body IK controller tests. The verification environment used for this README did not install `mink`.

---

## Experimental Results & Training Forecast

The following table separates **verified** results from **previously reported / artifact-recorded** results, the **separate scratch baseline**, and **theoretical projections**.

| Item | Value | Provenance and status |
| --- | --- | --- |
| Example-policy evaluation on test seeds `30000`-`30011` | **12/12 lifts**, **7.38 cm** mean peak lift (7.3808 cm), **53.5** mean steps | **Verified by re-run** with `panda_motion.py example --episodes 12 --headless`; matches `panda_example_results.csv`. This is inference-only state-based evaluation, not a held-out vision or real-world result. |
| Guided preliminary training | **8 demos**, **260 SAC steps** | **Previously reported / artifact-recorded**, not independently reproduced by a fresh training run in this summary. Local artifacts record validation rows at 0, 250, and 260 SAC steps; `PANDA_GUIDE.md` also documents the bundled example weights as coming from 8 demonstration attempts, 650 supervised updates, and 250 SAC environment steps. |
| Scratch SAC baseline (no demonstrations) | 0.0 validation success at 5,000 and 10,000 steps (6 episodes each) | **Separate, incomplete scratch baseline** from local run artifacts. It is not a finished baseline and is not part of the verified 12/12 result. |
| Planned long-run training budget | **500,000 planned steps** | **Theoretical projection target**, not a completed run. |
| Estimated training duration | **6.9–13.9 h** estimate | **Projection only**, based on a sustained throughput of **10–20 steps/sec**: `500,000 / 20 = 25,000 s = 6.94 h` and `500,000 / 10 = 50,000 s = 13.89 h`. Actual time depends on hardware, rendering, resets, and evaluation overhead; it was not measured for a full 500,000-step run here. |

### Supplied Screen Recordings

Both screen recordings supplied with the preliminary report are linked below. They are illustrative diagnostic captures of the live Panda training viewer from a single machine/run, not held-out evaluation evidence.

[Recorded training clip 1 - live Panda training viewer (7.4 s)](docs/media/recorded_training/live_sac_training_085553.mp4)

![Poster frame for recorded training clip 1](docs/media/recorded_training/live_sac_training_085553_poster.png)

[Recorded training clip 2 - live Panda training viewer (13.8 s)](docs/media/recorded_training/live_sac_training_085725.mp4)

![Poster frame for recorded training clip 2](docs/media/recorded_training/live_sac_training_085725_poster.png)

### Supplied Dashboard Screenshots

Both screenshots supplied with the preliminary report show the live Panda training dashboard at `2,653 / 5,000` steps and `15,183 / 500,000` steps:

![Live dashboard screenshot at 2,653 of 5,000 steps](docs/media/live_dashboard/live_dashboard_075929_2653_steps.png)

[Open the 2,653-step dashboard screenshot](docs/media/live_dashboard/live_dashboard_075929_2653_steps.png)

![Live dashboard screenshot at 15,183 of 500,000 steps](docs/media/live_dashboard/live_dashboard_085652_15183_steps.png)

[Open the 15,183-step dashboard screenshot](docs/media/live_dashboard/live_dashboard_085652_15183_steps.png)

Reserved media placeholders are documented in [`docs/media/README.md`](docs/media/README.md):

- [`docs/media/autonomous_grasping/`](docs/media/autonomous_grasping/README.md): no autonomous-grasping video has been recorded yet.
- [`docs/media/final_evaluation/`](docs/media/final_evaluation/README.md): no final held-out evaluation video has been recorded yet.

No graphs or generated score charts are included in the repository.

---

## Visual Robustness: Camera Corruption

Camera corruption support lives in `robosuite/utils/image_corruptions.py` and integrates with the observable pipeline in `robosuite/environments/robot_env.py` and `robosuite/utils/observables.py`. Corruption is disabled by default, so standard camera observations remain unchanged.

### Supported corruptions

| Name | Corrupter class | Severity 1-5 parameter values |
| --- | --- | --- |
| `gaussian_noise` | `GaussianNoiseCorrupter` | standard deviation `0.04`, `0.08`, `0.12`, `0.18`, `0.26` |
| `salt_pepper` | `SaltAndPepperCorrupter` | pixel amount `0.01`, `0.03`, `0.05`, `0.08`, `0.12` |
| `occlusion` | `OcclusionCorrupter` | patch fraction `0.08`, `0.12`, `0.18`, `0.25`, `0.35` |
| `motion_blur` | `MotionBlurCorrupter` | odd kernel size `3`, `5`, `7`, `9`, `13` |
| `low_light` | `LowLightCorrupter` | brightness `0.85`, `0.70`, `0.55`, `0.40`, `0.25` |
| `jpeg` | `JPEGCorrupter` | JPEG quality `80`, `60`, `40`, `25`, `12` |

Severity levels follow the ImageNet-C 1-5 convention (Hendrycks and Dietterich, 2019). `severity` must be an integer in `{1, 2, 3, 4, 5}`; booleans, floats, and out-of-range values raise `ValueError`. Every corrupter copies its input, preserves image shape and dtype, and leaves the source array unchanged. JPEG compression requires `uint8` images.

### Attaching corruption to camera observations

```python
import robosuite as suite

env = suite.make(
    "Lift",
    robots="Panda",
    seed=7,
    has_renderer=False,
    has_offscreen_renderer=True,
    use_camera_obs=True,
    camera_names="agentview",
    camera_heights=64,
    camera_widths=64,
)
try:
    clean = env.reset()["agentview_image"].copy()

    env.set_camera_corruption(
        ["gaussian_noise", "occlusion"],
        severity=2,
        temporal=True,
        persistent_occlusion=True,
        cameras="agentview",  # a single name or a sequence of camera / *_image names
    )
    first = env.reset(seed=44)["agentview_image"].copy()
    second = env.reset(seed=44)["agentview_image"].copy()
    assert (first == second).all()  # same seed reproduces the corruption stream

    env.set_camera_corruption(None, cameras="agentview")  # restore clean images
    restored = env.reset(seed=44)["agentview_image"].copy()
finally:
    env.close()
```

Temporal and persistent behavior:

- `temporal=True` keeps random corruption parameters fixed until the observable is reset, including the Gaussian noise field, salt-and-pepper mask, motion-blur angle, JPEG quality draw, and occlusion patches. Cached fields/patches are keyed by image dimensions.
- `persistent_occlusion=True` freezes occlusion patches until reset even when `temporal=False`.
- `CompositeImageCorrupter` applies corruptions in sequence, shares one RNG for the pipeline, and resets child corrupters together; `create_image_corrupter(..., temporal=True)` propagates temporal behavior to its children.
- Each camera uses an independent RNG stream derived from the environment seed and a stable hash of the camera name. Camera noise never consumes draws from the physics RNG and is reproducible across fresh processes regardless of `PYTHONHASHSEED`.
- Corruptions are applied inside each camera's `Observable` after rendering and before concatenated vision states are built; aggregate `image-state` observations inherit the per-camera corruption.
- `env.reset()` clears temporal caches, and `env.reset(seed=...)` additionally reseeds the per-camera RNG stream.

Direct factory API:

```python
from robosuite.utils.image_corruptions import (
    create_image_corrupter,
    create_jpeg_corrupter,
    create_motion_blur_corrupter,
    severity_table,
)

corrupter = create_image_corrupter(
    ["motion_blur", "jpeg"], severity=3, seed=0, temporal=True
)
# severity_table() returns a copy of the severity parameter mapping.
```

The individual factories are `create_gaussian_image_corrupter`, `create_salt_and_pepper_corrupter`, `create_occlusion_corrupter`, `create_motion_blur_corrupter`, `create_low_light_corrupter`, `create_jpeg_corrupter`, and `create_image_corrupter`.

---

## Reproducibility and Seeding

Seeding behavior is implemented across `robosuite/environments/base.py`, environment/object/sampler code, `robosuite/wrappers/gym_wrapper.py`, and `robosuite/utils/random_utils.py`.

- Passing `seed=...` to `suite.make(...)` seeds object-size sampling, placement samplers, robot initialization noise, and per-camera RNG streams.
- When `seed=None`, the environment draws its initial seed from NumPy's global RNG, so `np.random.seed(...)` before `suite.make(...)` reproduces construction and resets across fresh interpreter processes.
- `env.reseed(seed)` and `env.reset(seed=...)` reseed in place before an episode. Existing placement samplers keep referencing the same `env.rng` object; seeds must be integers (`str` and `bool` are rejected with `TypeError`).
- Hard and soft resets are repeatable for a given seed, including object sizes, placements, robot initialization noise, and camera randomness.
- `GymWrapper.reset(seed=...)` synchronizes the wrapped environment and Gymnasium state without mutating NumPy's global RNG, and works with `gymnasium.vector.SyncVectorEnv`; distinct seeds produce distinct trajectories.
- `env.get_camera_rng(camera_name)` exposes independent camera streams derived from the environment seed and a stable camera-name hash. Camera draws do not advance `env.rng`.
- `robosuite.utils.random_utils.resolve_rng(rng=None, seed=None)` and `seed_from_global_rng()` centralize unseeded fallbacks: helpers such as `get_size`, `UniformRandomSampler`, `WipeArena`, `HammerObject`, `Robot.reset`, and `create_image_corrupter` draw deterministic seeds from NumPy's global RNG when no explicit generator or seed is supplied.
- `env.close()` and hard resets release native MuJoCo references and compiled robot models to prevent memory leaks across repeated resets/environment creation.

Example:

```python
import numpy as np
import robosuite as suite
from robosuite.wrappers.gym_wrapper import GymWrapper

env = suite.make(
    "Lift",
    robots="Panda",
    seed=7,
    has_renderer=False,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    hard_reset=False,
)
wrapped = GymWrapper(env)
try:
    np.random.seed(999)
    expected_global = np.random.random(5)
    np.random.seed(999)

    first, _ = wrapped.reset(seed=123)
    first_qpos = env.sim.data.qpos.copy()
    second, _ = wrapped.reset(seed=123)
    assert (env.sim.data.qpos == first_qpos).all()
    assert np.allclose(np.random.random(5), expected_global)  # global RNG untouched

    # Independent per-camera stream:
    draws = env.get_camera_rng("agentview").random(4)
finally:
    wrapped.close()
```

---

## Panda Lift Training and Evaluation

The Panda scripts use simulator-state observations and fixed wrist orientation. No camera pixels enter the current policies; the camera-corruption API is available for future vision-based experiments.

| Script | Purpose |
| --- | --- |
| `panda_motion.py` | Imitation-warm-started SAC on Panda Lift: 8 programmed practice demonstrations, 650 supervised updates, then demonstration-regularized SAC with validation every 5,000 steps. Modes: `train`, `eval`, `watch`, `example`. |
| `panda_rl.py` | Standalone state-based SAC baseline on Panda Lift. Modes: `test`, `train`, `resume`, `eval`, `watch`. |
| `panda_live_lite.py` / `panda_live.py` | Lightweight and full live SAC training viewers. |
| `panda_dashboard.py` | Read-only dashboard/evaluation viewer for `panda_rl.py` checkpoints. |
| `panda_simulation.py` | Minimal headless Panda simulation script. |

### Quick start

```powershell
Set-Location D:\robosuite

# Verified example-policy evaluation (12 test seeds):
.\.venv\Scripts\python.exe panda_motion.py example --episodes 12 --headless

# Train, inspect, and evaluate guided SAC:
.\.venv\Scripts\python.exe panda_motion.py train --steps 5000
.\.venv\Scripts\python.exe panda_motion.py watch --episodes 10
.\.venv\Scripts\python.exe panda_motion.py eval --episodes 50

# Separate scratch SAC baseline (no demonstrations):
.\.venv\Scripts\python.exe panda_motion.py train --steps 5000 --scratch --headless
.\.venv\Scripts\python.exe panda_motion.py watch --episodes 10 --scratch
.\.venv\Scripts\python.exe panda_motion.py eval --episodes 50 --scratch
```

Notes:

- `--steps` is the total target including resumed SAC steps; `--headless` skips rendering.
- Run one trainer at a time per run directory. Guided and scratch runs write separately to `panda_motion_runs/guided/` and `panda_motion_runs/scratch/` (ignored by Git). Checkpoints contain `policy.zip` and `memory.pkl`; `current.txt` selects the latest resumable checkpoint. Only load checkpoints you trust.
- Use `--scratch` consistently on `train`, `watch`, and `eval` to keep the demonstration-free baseline separate from guided training. Compare success rates across trainers, not raw reward values, because reward scales differ.
- For the standalone SAC baseline, use `panda_rl.py test` as a quick environment/action/replay-buffer smoke test; training artifacts go to `panda_runs/` (ignored by Git).
- See [`PANDA_GUIDE.md`](PANDA_GUIDE.md) for controls, viewer shortcuts, checkpoint behavior, and the bundled `panda_example.npz` notes.

### Evaluation protocol

- Validation uses 6 fixed placements (`VALID_SEED = 10000`); practice uses 8 attempts (`DEMO_SEED = 2000`).
- The example policy and final test paths use seeds `30000` through `30011` for the reported 12-episode result in `panda_example_results.csv`.
- A win requires grasping the cube at least 5 cm above its reset height for 5 consecutive steps; each episode has a 150-step horizon.
- The example policy is inference-only, reads numeric weights from `panda_example.npz`, and cannot overwrite training state.

---

## Verification and Tests

### Targeted visual-robustness and reproducibility tests

Run with the local `.venv` on Windows (Python 3.13.2, robosuite 1.5.2, MuJoCo 3.9.0, NumPy 2.5.5, PyTorch 2.16.0+cpu, Stable-Baselines3 2.9.2, Gymnasium 1.2.3, OpenCV 5.1.0, pytest 9.2.0):

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m pytest `
  tests\test_utils\test_image_corrupters.py `
  tests\test_utils\test_random_utils.py `
  tests\test_wrappers\test_gym_wrapper_seed.py `
  tests\test_environments\test_camera_corruption.py `
  tests\test_environments\test_env_seed_reproducibility.py -q
```

Result in this environment: **48 passed, 16 warnings in 57.38 s**.

These tests cover all corruption types, shape/dtype/input preservation, severity validation, temporal/persistent caching, composite reset behavior, camera selection/clearing, cross-process camera RNG reproducibility under different `PYTHONHASHSEED` values, direct and `GymWrapper` reset seeding for hard/soft resets, global NumPy RNG preservation, vectorized environment seeding, and memory cleanup across isolated interpreters.

### Isolated full-suite run

The full test suite is run one file per fresh interpreter to avoid accumulating native MuJoCo allocations on memory-constrained Windows hosts:

```powershell
.\.venv\Scripts\python.exe _run_suite_isolated.py
```

Result: **20/22 test files passed**. Two files had unresolved failures on this 16 GB Windows host:

- `tests/test_controllers/test_composite_controllers.py`: **30 passed, 6 skipped, 18 failed**. One failure (`None-GR1FixedLowerBody`) is the optional `mink==0.0.5` dependency; the other 17 failed with MuJoCo's `ValueError: Error: engine error: Could not allocate memory` under host memory pressure.
- `tests/test_environments/test_env_determinism.py`: **1 failed** with the same MuJoCo memory-allocation error while constructing two simultaneous offscreen-rendered `Door` environments.

All other 20 test files passed, including `test_all_environments.py` (1 passed, 120 warnings), `test_env_seed_reproducibility.py` (16 passed), `test_camera_corruption.py` (5 passed), `test_image_corrupters.py`, `test_random_utils.py`, `test_gym_wrapper_seed.py`, all gripper/robot/composite-robot tests, and the remaining environment/controller/renderer tests.

### Panda workflow smoke tests

Run against the local `.venv` on 2026-12-24 with temporary run directories (existing training artifacts were not modified):

- **Standalone SAC from scratch** (`panda_rl.py test`, and an isolated 64-timestep `SAC` run): exited 0 with `PASS: environment, actions, replay buffer and SAC updates.`
- **Checkpoint recovery** (`panda_rl.py` save/load + replay buffer): saved 32 steps, reloaded the policy and 32-transition replay buffer, and continued to 40 steps.
- **Scratch train/resume** (`panda_motion.py train --scratch --headless --steps 1`, then `--steps 2`): saved `current.txt`, `policy.zip`, `memory.pkl`, and `best.zip`; resumed from the checkpoint and continued from 1 to 2 SAC steps (validation 0/6).
- **Guided warm-start/pretrained continuation** (`panda_motion.py train --headless --steps 1`, then `--steps 2`): 8/8 practice demonstrations lifted, 650 supervised imitation updates, 6/6 validation lifts at 0 SAC steps, then resumed from the checkpoint and continued from 1 to 2 SAC steps with 6/6 validation lifts.
- **Live viewer and dashboard**: `panda_live_lite.py` rendered 768x484 live panels and trained from 0 to 2 steps, then resumed from 2 to 4 steps; `panda_dashboard.py` loaded the saved checkpoint, wrote an evaluation CSV, and rendered 1200x804 panels.

### Panda verification

Re-running:

```powershell
.\.venv\Scripts\python.exe panda_motion.py example --episodes 12 --headless
```

exited with code 0 and printed `Network only: 12/12 lifts`. The generated/checked-in `panda_example_results.csv` contains 12 rows: mean peak lift **7.380833... cm** (reported as **7.38 cm**) and mean episode length **53.5 steps**.

### Environment notes

- Optional `mink==0.0.5` is not installed in the verification `.venv`; robosuite prints its expected warning about the GR1 whole-body IK controller. Install `.[mink]` if you need that controller.
- `robosuite_models` is not installed; robosuite prints its standard warning for robots from that optional package.
- Settings such as `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` are local test-host workarounds for memory pressure and are also passed to isolated subprocess tests. Run MuJoCo smoke tests sequentially on memory-constrained hosts; parallel simulator processes can hit the host allocation limit.

### Panda verification

Re-running:

```powershell
.\.venv\Scripts\python.exe panda_motion.py example --episodes 12 --headless
```

exited with code 0 and printed `Network only: 12/12 lifts`. The generated/checked-in `panda_example_results.csv` contains 12 rows: mean peak lift **7.380833... cm** (reported as **7.38 cm**) and mean episode length **53.5 steps**.

### Environment notes

- Optional `mink==0.0.5` is not installed in the verification `.venv`; robosuite prints its expected warning about the GR1 whole-body IK controller. Install `.[mink]` if you need that controller.
- `robosuite_models` is not installed; robosuite prints its standard warning for robots from that optional package.
- Settings such as `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` are local test-host workarounds for memory pressure and are also passed to isolated subprocess tests.

---

## Project Layout

| Path | Description |
| --- | --- |
| `robosuite/utils/image_corruptions.py` | Camera corruption implementations, severity table, and factories. |
| `robosuite/utils/random_utils.py` | Shared global-RNG fallback and RNG resolution helpers. |
| `robosuite/environments/base.py`, `robot_env.py`, `robosuite/wrappers/gym_wrapper.py` | Environment seeding/reseeding, camera RNGs, reset integration, and memory cleanup. |
| `robosuite/utils/observables.py` | Observable corruption/reset integration. |
| `robosuite/models/arenas/wipe_arena.py`, `robosuite/models/objects/composite/hammer.py`, `robosuite/utils/mjcf_utils.py`, `robosuite/utils/placement_samplers.py`, `robosuite/robots/robot.py` | Deterministic RNG plumbed through construction/reset paths. |
| `tests/test_utils/`, `tests/test_environments/`, `tests/test_wrappers/` | Unit, integration, cross-process, and reproducibility tests. |
| `panda_motion.py`, `panda_rl.py`, `panda_live*.py`, `panda_dashboard.py`, `panda_simulation.py`, `PANDA_GUIDE.md`, `panda_example.npz`, `panda_example_results.csv` | Panda Lift experiment scripts, documentation, example weights, and results. |
| `docs/media/` | Recorded videos, poster frames, dashboard screenshots, and media placeholders. |
| `docs/modules/sensors.md`, `docs/modules/environments.md`, `AUTHORS`, `docs/acknowledgement.md` | Extension documentation and contributor credits. |

---

## Provenance, Scope, and Limitations

- **Simulation only:** all results apply to the simulated Panda Lift task and the specific seeds/configurations reported here. No real-world accuracy, sim-to-real transfer, or visual-policy generalization claim is made.
- **Example result status:** the 12/12 lift result, 7.38 cm mean peak lift, and 53.5 mean steps were verified by re-running the example policy on test seeds `30000`-`30011`. The policy uses simulator state, not camera images.
- **Previously reported guided run:** the 8 demos / 260 SAC steps figures are documented from the preliminary report and local run artifacts; they were not independently re-trained and re-verified in this summary. Local training directories and checkpoints are ignored by Git rather than committed.
- **Scratch baseline:** the local scratch run is incomplete (0.0 validation success at 5,000 and 10,000 steps over 6 episodes each) and is kept separate from the verified example result.
- **Training forecast:** 500,000 planned steps and the 6.9–13.9 h estimate are projections. The duration assumes sustained throughput of 10–20 steps/sec and is not a measured full-run time.
- **Media:** the supplied recordings and screenshots are raw diagnostic captures of a single machine/run, not held-out evaluation evidence. The `autonomous_grasping` and `final_evaluation` folders are placeholders because no such videos have been recorded yet.
- **Optional dependency and host memory limits:** one full-suite GR1 composite-controller test requires the optional `mink==0.0.5` package, which is absent in the verification environment. Seventeen additional composite-controller cases and the environment-determinism test hit MuJoCo `Could not allocate memory` errors on the 16 GB verification host; they are reported as unresolved environment/memory failures rather than passes.

---

## Upstream robosuite, Citation, and License

**robosuite** is a simulation framework powered by the [MuJoCo](http://mujoco.org/) physics engine for robot learning, developed as part of the [Advancing Robot Intelligence through Simulated Environments (ARISE) Initiative](https://github.com/ARISE-Initiative). This repository preserves the upstream robosuite source code, Git history, MIT license, and original credits; see `LICENSE`, `AUTHORS`, `docs/acknowledgement.md`, and the [upstream repository](https://github.com/ARISE-Initiative/robosuite).

Please cite [**robosuite**](https://robosuite.ai) if you use this framework in your publications:

```bibtex
@inproceedings{robosuite2020,
  title={robosuite: A Modular Simulation Framework and Benchmark for Robot Learning},
  author={Yuke Zhu and Josiah Wong and Ajay Mandlekar and Roberto Mart\'{i}n-Mart\'{i}n and Abhishek Joshi and Soroush Nasiriany and Yifeng Zhu and Kevin Lin},
  booktitle={arXiv preprint arXiv:2009.12293},
  year={2020}
}
```

**License:** MIT License, Copyright (c) 2022 Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab. The upstream `LICENSE` file is unchanged and also contains the notice for the partial DeepMind MuJoCo implementation (Apache License 2.0). The RoboRobust repository's initial MIT license notice (Copyright (c) 2026 TAHSIN) is preserved in `LICENSE-ROBOROBUST`; `LICENSE` remains the unchanged upstream robosuite license. The research extension by Muhammad Tahseen Nazar is distributed under the same MIT License.
