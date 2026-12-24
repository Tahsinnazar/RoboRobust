"""Panda Lift | imitation warm start followed by demonstration-regularized SAC.

Uses state observations and fixed wrist orientation. No camera pixels enter the
policy. Only the demonstration phase uses the scripted controller. Validation
and test use the network alone. Run alongside panda_rl.py and panda_live_lite.py.
"""

import argparse
import csv
import os
import tempfile
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import panda_rl as rl
from panda_live_lite import LiveLift, StopLive

ROOT = Path(__file__).resolve().parent / "panda_motion_runs"
DEMO_SEED = 2000
VALID_SEED = 10000
TEST_SEED = 30000


class MotionEnv(LiveLift):
    """Relative pose, contact, finger opening and lift progress in scaled units."""

    def __init__(self, target, writer, log, show):
        super().__init__(target, writer, log)
        self.visible = show
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (10,), dtype=np.float32
        )
        self.total = 0
        self.phase = "Demonstration"
        self.base_seed = 40000

    def state(self, o):
        super().state(o)
        d = self.delta
        xy = np.linalg.norm(d[:2])
        return np.array(
            [
                *np.clip(d * 24, -3, 3),
                min(2, xy * 30),
                np.exp(-((xy / 0.016) ** 2)),
                np.exp(-((d[2] / 0.014) ** 2)),
                self.grasp,
                np.linalg.norm(o[self.fingers]) * 18,
                (self.cube[2] - self.start_z) * 10,
                self.held / 5,
            ],
            np.float32,
        )

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = self.base_seed
            self.base_seed += 1
        state, meta = super().reset(seed=seed, options=options)
        self.last_distance = float(np.linalg.norm(self.delta))
        self.last_height = 0.0
        self.last_contact = False
        self.last_action = np.zeros(4, np.float32)
        return state, meta

    def reward_for(self, action, info, win):
        # Reward progress, not camping beside the cube. Penalize jerk slightly.
        distance = float(np.linalg.norm(self.delta))
        height = float(np.clip(info["height"], 0, 0.07)) if self.grasp else 0.0
        reward = (
            6 * (self.last_distance - distance)
            + 0.4 * (int(self.grasp) - int(self.last_contact))
            + 20 * (height - self.last_height)
            - 0.007
            - 0.002 * float(np.square(action - self.last_action).sum())
            + 10 * win
        )
        self.last_distance, self.last_height, self.last_contact = (
            distance,
            height,
            self.grasp,
        )
        self.last_action = action.copy()
        return reward

    def mode_label(self):
        return self.phase


def demonstration(env):
    """Approach above the block, align, close both pads, then lift."""
    d = env.delta
    aligned = np.linalg.norm(d[:2]) < 0.012
    if env.grasp:
        return np.array([0, 0, 0.72, 0.95], np.float32)
    off = 0.003 if aligned else 0.08
    return np.array(
        [
            *np.clip(23 * (d + [0, 0, off]), -0.85, 0.85),
            0.95 if aligned and d[2] > -0.01 else -0.95,
        ],
        np.float32,
    )


class GuidedSAC(rl.SAC):
    """SAC with a supervised anchor on successful practice grasps."""

    def imitation_loss(self):
        batch = torch.randint(len(self.examples), (128,))
        mean, log_std, _ = self.actor.get_action_dist_params(self.examples[batch])
        return (
            torch.nn.functional.mse_loss(mean.tanh(), self.labels[batch])
            + 0.04 * (log_std + 2.4).square().mean()
        )

    def imitate(self):
        self.actor.optimizer.zero_grad()
        self.imitation_loss().backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor.optimizer.step()

    def train(self, gradient_steps, batch_size=128):
        # Add an imitation penalty to the actor gradient before its Adam update.
        if self.examples is None:
            return super().train(gradient_steps, batch_size)

        def anchor(optimizer, args, kwargs):
            with torch.enable_grad():
                (20.0 * self.imitation_loss()).backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)

        hook = self.actor.optimizer.register_step_pre_hook(anchor)
        try:
            super().train(gradient_steps, batch_size)
        finally:
            hook.remove()


def practice(model, env, attempts):
    xs, ys = [], []
    for i in range(attempts):
        x, _ = env.reset(seed=DEMO_SEED + i)
        path = []
        for _ in range(rl.HORIZON):
            a = demonstration(env)
            y, r, win, limit, info = env.step(a)
            path.append((x, y, a, r, win, info))
            if env.stop:
                raise StopLive()
            x = y
            if win or limit:
                break
        if win:
            for x, y, a, r, done, info in path:
                xs.append(x)
                ys.append(a)
                model.replay_buffer.add(
                    x, y, a, np.array([r]), np.array([done]), [info]
                )
        print(f"Practice {i + 1}/{attempts}: {'lift' if win else 'miss'}", flush=True)
    if not xs:
        raise SystemExit("No successful demonstrations. Try --scratch to run pure SAC.")
    model.examples = torch.tensor(np.stack(xs))
    model.labels = torch.tensor(np.stack(ys))
    for _ in range(650):
        model.imitate()


def evaluate(model, env, episodes, start):
    wins = 0
    for i in range(episodes):
        x, _ = env.reset(seed=start + i)
        for _ in range(rl.HORIZON):
            action, _ = model.predict(x, deterministic=True)
            x, _r, win, limit, _info = env.step(action)
            if env.stop:
                raise StopLive()
            if win or limit:
                break
        wins += int(win)
    print(f"Network only: {wins}/{episodes} lifts", flush=True)
    return wins / episodes


def begin_phase(env, name, total, target):
    env.phase = name
    env.results.clear()
    env.wins = 0
    env.total = total
    env.target = target
    env.writer.phase = name
    print(f"Phase: {name}", flush=True)


class EpisodeLog:
    def __init__(self, file):
        self.writer = csv.writer(file)
        self.writer.writerow(
            [
                "phase",
                "phase_step",
                "episode_in_phase",
                "success",
                "steps",
                "reward",
                "peak_cm",
            ]
        )

    def writerow(self, row):
        self.writer.writerow([self.phase, *row])


def save_checkpoint(model, env, root):
    """Publish a complete pair via an atomic pointer. Retain the prior generation."""
    model.next_seed = env.base_seed
    stage = Path(tempfile.mkdtemp(prefix="checkpoint_", dir=root))
    model.save(stage / "policy.zip")
    model.save_replay_buffer(stage / "memory.pkl")
    pointer = root / "current.txt"
    tmp = root / "next.tmp"
    tmp.write_text(stage.name, encoding="ascii")
    os.replace(tmp, pointer)
    print(f"Saved {model.num_timesteps:,} SAC steps", flush=True)
    old = sorted(
        root.glob("checkpoint_*"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for folder in old[2:]:
        # Only remove known, superseded program files in this run.
        if folder != stage and folder.is_dir() and not folder.is_symlink():
            for name in ("policy.zip", "memory.pkl"):
                (folder / name).unlink(missing_ok=True)
            if not any(folder.iterdir()):
                folder.rmdir()


class Progress(rl.BaseCallback):
    def __init__(self, root):
        super().__init__()
        self.root = root

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        env = self.training_env.envs[0].unwrapped
        if env.stop:
            raise StopLive()
        if self.num_timesteps % 500 == 0:
            print(
                f"{self.num_timesteps:,} steps | block wins {env.wins}/{len(env.results)}",
                flush=True,
            )
        if self.num_timesteps == 500 or self.num_timesteps % 2500 == 0:
            save_checkpoint(self.model, env, self.root)


def validate(model, env, root):
    begin_phase(env, "Validation", 0, 6 * rl.HORIZON)
    rate = evaluate(model, env, 6, VALID_SEED)
    with (root / "validation.csv").open("a", newline="") as f:
        if f.tell() == 0:
            f.write("training_steps,success_rate,episodes\n")
        csv.writer(f).writerow([model.num_timesteps, rate, 6])
    if rate > model.best_score:
        model.best_score = rate
        model.save(root / "candidate.zip")
        os.replace(root / "candidate.zip", root / "best.zip")
        print(f"Best model saved ({rate:.1%} validation).", flush=True)


class ExamplePolicy:
    """Read only numeric weights. The example cannot overwrite training state."""

    def __init__(self):
        self.net = torch.nn.Sequential(
            torch.nn.Linear(10, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 4),
            torch.nn.Tanh(),
        )
        with np.load(
            Path(__file__).with_name("panda_example.npz"), allow_pickle=False
        ) as weights:
            for layer, key in zip([0, 2, 4], ["latent_pi.0", "latent_pi.2", "mu"]):
                self.net[layer].load_state_dict(
                    {
                        k: torch.from_numpy(weights[key + "." + k])
                        for k in ("weight", "bias")
                    }
                )
        self.net.eval()

    @torch.inference_mode()
    def predict(self, obs, deterministic=True):
        return self.net(torch.from_numpy(obs)).numpy(), None


def run(args, env, root):
    if args.mode == "example":
        begin_phase(env, "Example policy", 0, args.episodes * rl.HORIZON)
        evaluate(ExamplePolicy(), env, args.episodes, TEST_SEED)
        return
    best = root / "best.zip"
    if args.mode in ("watch", "eval"):
        if not best.exists():
            raise SystemExit("Run train first to generate best.zip.")
        model = GuidedSAC.load(best, device="cpu")
        print(f"Best policy from SAC step {model.num_timesteps:,}.", flush=True)
        begin_phase(env, "Test", 0, args.episodes * rl.HORIZON)
        evaluate(model, env, args.episodes, TEST_SEED)
        return
    pointer = root / "current.txt"
    if pointer.exists():
        generation = root / pointer.read_text(encoding="ascii").strip()
        model = GuidedSAC.load(generation / "policy.zip", env=env, device="cpu")
        model.load_replay_buffer(generation / "memory.pkl")
        env.base_seed = model.next_seed
        print(f"Resuming at {model.num_timesteps:,} steps", flush=True)
    else:
        model = GuidedSAC(
            "MlpPolicy",
            env,
            seed=42,
            device="cpu",
            buffer_size=50000,
            learning_starts=3000 if args.scratch else 0,
            learning_rate=0.0002,
            ent_coef="auto" if args.scratch else "auto_0.01",
            batch_size=128,
            policy_kwargs={"net_arch": [128, 128]},
        )
        model.best_score = -1.0
        model.examples = None
        if not args.scratch:
            begin_phase(env, "Practice", 0, 8 * rl.HORIZON)
            for group in model.actor.optimizer.param_groups:
                group["lr"] = 0.0007
            practice(model, env, 8)
            for group in model.actor.optimizer.param_groups:
                group["lr"] = 0.0002
        save_checkpoint(model, env, root)
    try:
        if not best.exists() and not args.scratch:
            validate(model, env, root)
            save_checkpoint(model, env, root)
        while model.num_timesteps < args.steps:
            # Reuse the same simulator to limit RAM. Never continue from validation state.
            start = model.num_timesteps
            end = min(args.steps, start + 5000)
            begin_phase(env, "SAC training", start, args.steps)
            model.set_env(env, force_reset=True)
            model.learn(end - start, reset_num_timesteps=False, callback=Progress(root))
            save_checkpoint(model, env, root)
            validate(model, env, root)
            save_checkpoint(model, env, root)
        print("Target reached. Use watch or eval, or increase --steps.")
    except (StopLive, KeyboardInterrupt):
        save_checkpoint(model, env, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "eval", "watch", "example"))
    parser.add_argument(
        "--steps",
        type=int,
        default=100000,
        help="Total target including resumed SAC steps.",
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--headless", action="store_true", help="Skip all rendering.")
    parser.add_argument(
        "--scratch",
        action="store_true",
        help="Separate pure SAC run with no demonstrations.",
    )
    args = parser.parse_args()
    if args.steps <= 0 or not 1 <= args.episodes <= 9999:
        parser.error("Invalid steps or episodes.")
    root = ROOT / ("scratch" if args.scratch else "guided")
    root.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    with (root / f"{args.mode}_{name}.csv").open(
        "x", newline="", encoding="utf8"
    ) as log:
        env = MotionEnv(
            args.steps, EpisodeLog(log), log, args.mode != "eval" and not args.headless
        )
        try:
            run(args, env, root)
        except (StopLive, KeyboardInterrupt):
            print("Stopped. Any completed checkpoint is retained.")
        finally:
            env.close()


if __name__ == "__main__":
    main()
