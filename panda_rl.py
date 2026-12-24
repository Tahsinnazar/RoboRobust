"""Panda Lift: Soft Actor-Critic from simulator state. Run python panda_rl.py --help."""
import argparse
import os
from pathlib import Path
import time
import torch
import numpy as np
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
import robosuite as suite

ROOT = Path(__file__).resolve().parent / "panda_runs"
HORIZON = 150
torch.set_num_threads(1)


class Lift(gym.Env):
    """Fixed wrist orientation. Policy chooses all translation and gripper commands."""
    def __init__(self, seed):
        self.sim = suite.make("Lift", robots="Panda", seed=seed, control_freq=20,
                              has_renderer=False, has_offscreen_renderer=False,
                              use_camera_obs=False, hard_reset=False, ignore_done=True,
                              initialization_noise=None)
        self.action_space = gym.spaces.Box(-1., 1., (4,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (16,), dtype=np.float32)
        assert self.sim.action_dim == 7, "Expected Panda's default OSC_POSE controller"
        self.robot = self.sim.robots[0]
        self.gripper = self.robot.gripper[self.robot.arms[0]]

    def state(self, o):
        self.cube = o["cube_pos"].copy()
        self.delta = self.cube - o[self.eef]
        self.grasp = bool(self.sim._check_grasp(self.gripper, self.sim.cube.contact_geoms))
        return np.r_[self.delta * 5, (self.cube - [0,0,0.82]) * 5,
                     o[self.fingers] * 25, self.grasp, o["robot0_joint_vel"] * 0.2].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.sim.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
        o = self.sim.reset()
        self.eef = next(k for k in o if k.endswith("_eef_pos"))
        self.fingers = next(k for k in o if k.endswith("_gripper_qpos"))
        self.start_z = float(o["cube_pos"][2])
        self.t = self.held = 0
        return self.state(o), {}

    def step(self, action):
        u = np.zeros(7)
        u[:3] = 0.6 * action[:3]
        u[-1] = action[-1]
        o, _, _, _ = self.sim.step(u)
        self.t += 1
        state = self.state(o)
        height = float(self.cube[2]) - self.start_z
        self.held = self.held + 1 if self.grasp and height >= 0.05 else 0
        success = self.held >= 5
        reach = 1 - np.tanh(7 * np.linalg.norm(self.delta))
        reward = 0.4 * reach + self.grasp * (0.6 + np.clip(height / 0.05, 0, 1))
        reward += 100 * success
        return state, float(reward), success, self.t >= HORIZON and not success, {
            "is_success": success, "height": height, "grasp": self.grasp}

    def close(self):
        self.sim.close()


def save(model, folder):
    folder.mkdir(exist_ok=True, parents=True)
    for method, name in [(model.save_replay_buffer,"memory.pkl"), (model.save,"policy.zip")]:
        tmp = folder / ("writing_" + name)
        method(tmp)
        os.replace(tmp, folder / name)
    print(f"Saved at {model.num_timesteps:,} steps in {folder}", flush=True)


class Progress(BaseCallback):
    def _on_step(self):
        if self.num_timesteps % 1000 == 0:
            results = list(self.model.ep_success_buffer)
            rate = np.mean(results) if results else 0.
            print(f"{self.num_timesteps:,} steps | last {len(results)} training episodes: "
                  f"{rate:.1%} lifted", flush=True)
        if self.num_timesteps % 10000 == 0:
            save(self.model, ROOT)
        return True


def new_model(env, test=False):
    return SAC("MlpPolicy", env, device="cpu", seed=42, learning_starts=16 if test else 3000,
               buffer_size=1000 if test else 100000, batch_size=16 if test else 128,
               train_freq=1, gradient_steps=1, gamma=0.98, learning_rate=3e-4,
               policy_kwargs=dict(net_arch=[128,128]), verbose=0)


def frame_renderer(env):
    import mujoco
    sim = env.sim.sim
    m = sim.model._model
    m.vis.global_.offwidth, m.vis.global_.offheight = 480, 360
    m.vis.quality.offsamples, m.vis.quality.shadowsize = 0, 512
    renderer = mujoco.Renderer(m, height=360, width=480)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = 130, -22, 1.85
    cam.lookat[:] = [-0.16, 0, 1.03]
    opt = mujoco.MjvOption()
    opt.geomgroup[:2] = [0, 1]

    def frame():
        renderer.update_scene(sim.data._data, camera=cam, scene_option=opt)
        return renderer.render()
    return renderer, cam, frame


def evaluate(model, env, episodes, watch):
    wins = 0
    renderer = None
    try:
        for i in range(episodes):
            obs, _ = env.reset(seed=10000 + i)
            if watch and renderer is None:
                import cv2
                renderer, cam, frame = frame_renderer(env)
                title = "Panda SAC | Q quit | A/D orbit | W/S zoom"
                cv2.namedWindow(title, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(title, 960, 720)
            peak = 0.
            while True:
                tick = time.perf_counter()
                a, _ = model.predict(obs, deterministic=True)
                obs, _, win, timeout, info = env.step(a)
                peak = max(peak, info["height"])
                if watch:
                    img = cv2.cvtColor(frame(), cv2.COLOR_RGB2BGR)
                    label = "Lifted!" if win else ("Grasp" if info["grasp"] else "Attempt")
                    cv2.putText(img, f"{i+1}/{episodes}  {label}  {info['height']*100:.1f} cm",
                                (10,24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,200,50), 2)
                    cv2.imshow(title, img)
                    key = cv2.waitKey(700 if win else max(1, int(50-1000*(time.perf_counter()-tick)))) & 255
                    if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                        return
                    cam.azimuth += 5 * ((key == ord("d")) - (key == ord("a")))
                    cam.distance = np.clip(cam.distance + .1*((key == ord("s"))-(key == ord("w"))), .4, 5)
                if win or timeout:
                    wins += int(win)
                    print(f"Trial {i+1}: {'SUCCESS' if win else 'miss'} | peak {peak*100:.1f} cm", flush=True)
                    break
        print(f"Evaluation: {wins}/{episodes} successful lifts ({wins/episodes:.1%})")
    finally:
        if renderer is not None:
            renderer.close()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["test","train","resume","eval","watch"])
    parser.add_argument("--steps", type=int, default=100000, help="Additional training steps")
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    policy = ROOT / "policy.zip"
    if args.steps < 1 or args.episodes < 1:
        parser.error("Use positive step and episode counts.")
    if args.mode == "train" and policy.exists():
        parser.error("Saved training found. Use resume to continue.")
    if args.mode in ("resume", "watch", "eval") and not policy.exists():
        parser.error("Run train first.")
    env = Lift(42)
    try:
        if args.mode == "test":
            from stable_baselines3.common.env_checker import check_env
            check_env(env)
            model = new_model(env, True)
            model.learn(64)
            print("PASS: environment, actions, replay buffer and SAC updates.")
        elif args.mode in ("eval","watch"):
            evaluate(SAC.load(policy, device="cpu"), env, args.episodes, args.mode=="watch")
        else:
            if args.mode == "resume":
                model = SAC.load(policy, env=env, device="cpu")
                model.load_replay_buffer(ROOT/"memory.pkl")
                env.reset(seed=42+model.num_timesteps)
            else:
                model = new_model(env)
            print(f"Starting at {model.num_timesteps:,} steps. Press Ctrl+C once to save and stop.", flush=True)
            try:
                model.learn(args.steps, reset_num_timesteps=False, callback=Progress())
            except KeyboardInterrupt:
                print("Stopping...")
            save(model, ROOT)
    finally:
        env.close()


if __name__ == "__main__":
    main()
