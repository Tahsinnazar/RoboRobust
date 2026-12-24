"""Live SAC training. --steps specifies the total target including resumed steps."""

import argparse
import csv
import time
from datetime import datetime

import cv2
import numpy as np

import panda_rl as rl

TITLE = "Panda | Live SAC training"
BG, CARD, LINE = (23, 18, 14), (39, 31, 24), (68, 57, 47)
WHITE, DIM = (247, 244, 237), (193, 177, 158)
MINT, AMBER, BLUE = (172, 224, 88), (106, 185, 255), (247, 179, 111)


cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def panel(self, episode, phase, dist, grasp):
    im = self.canvas
    im[:38] = BG
    im[38:398, 480:] = CARD
    im[398:] = BG
    self.renderer.update_scene(
        self.sim.sim.data._data, camera=self.cam, scene_option=self.options
    )
    self.renderer.render(out=self.rgb)
    cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR, dst=im[38:398, :480])

    def text(x, y, s, size=0.47, c=WHITE):
        cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, c, 1, cv2.LINE_AA)

    text(12, 25, "PANDA   /   LIVE", 0.53, MINT)
    text(193, 25, phase if not self.paused else "PAUSED", 0.5)
    text(482, 25, f"{self.total:,} / {self.target:,} steps", 0.47, DIM)
    text(495, 65, f"Episode {episode}    |    {self.t}/{rl.HORIZON}", 0.5)
    text(495, 97, "SCORE", 0.43, DIM)
    text(625, 97, "SUCCESS", 0.43, DIM)
    text(495, 130, f"{self.scores[-1]:.2f}", 0.78)
    text(
        625,
        130,
        f"{self.wins / len(self.results):.0%}" if self.results else "--",
        0.78,
        MINT,
    )
    text(495, 158, f"{self.wins} lifts in {len(self.results)} completed", 0.44, DIM)
    im[175:176, 495:750] = LINE
    for j, (label, val) in enumerate(
        [
            ("Cube height", f"{self.heights[-1]:.1f} cm"),
            ("Peak lift", f"{max(0, max(self.heights)):.1f} cm"),
            ("Distance", f"{dist:.1f} cm"),
            ("Grip", "Both pads" if grasp else "Open / partial"),
            ("Hold", f"{self.held} / 5 steps"),
        ]
    ):
        text(495, 202 + 31 * j, label, 0.45, DIM)
        text(621, 202 + 31 * j, val, 0.45)
    im[345:351, 495:750] = LINE
    im[345:351, 495 : 495 + int(255 * min(1, max(0, self.heights[-1] / 5)))] = MINT
    text(495, 379, "Goal: grip + lift 5 cm for 5 steps", 0.435, MINT)
    text(12, 419, "HEIGHT", 0.41, DIM)
    text(12, 439, "5 cm", 0.41, AMBER)
    high = max(8, max(self.heights))

    def pos(i, v):
        return 85 + int(i * 384 / rl.HORIZON), 444 - int(39 * max(0, v) / high)

    cv2.line(im, pos(0, 5), pos(rl.HORIZON, 5), AMBER, 1)
    last = pos(0, 0)
    for i, h in enumerate(self.heights):
        now = pos(i + 1, h)
        cv2.line(im, last, now, BLUE, 2)
        last = now
    text(495, 420, "LAST 10   /   L lift   M miss", 0.42, DIM)
    for i, r in enumerate(self.results[-10:]):
        text(495 + 24 * i, 443, "L" if r[0] else "M", 0.5, MINT if r[0] else AMBER)
    text(12, 473, "Space pause   A/D orbit   W/S zoom   F speed   Q save & exit", 0.46)
    text(650, 473, "FAST" if not self.speed else f"{self.speed:g}x", 0.49, MINT)
    return im


class StopLive(Exception):
    pass


class LiveLift(rl.Lift):
    def __init__(self, target, writer, log):
        super().__init__(42)
        self.target, self.writer, self.log = target, writer, log
        self.speed = 1
        self.results = []
        self.wins = 0
        self.visible = True
        self.renderer = None
        self.stop = False
        self.paused = False

    def reset(self, **kw):
        state, info = super().reset(**kw)
        self.heights, self.scores = [], []
        if self.visible and self.renderer is None:
            try:
                import mujoco

                self.canvas = np.empty((484, 768, 3), dtype=np.uint8)
                self.rgb = np.empty((360, 480, 3), dtype=np.uint8)
                self.options = mujoco.MjvOption()
                self.options.geomgroup[:2] = [0, 1]
                self.renderer, self.cam, _ = rl.frame_renderer(self)
                cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(TITLE, 768, 484)
            except (MemoryError, cv2.error, RuntimeError) as exc:
                self.fallback(exc)
        return state, info

    def release_display(self):
        from contextlib import suppress

        self.canvas = self.rgb = None
        if self.renderer is not None:
            with suppress(Exception):
                self.renderer.close()
            self.renderer = None
        with suppress(Exception):
            cv2.destroyAllWindows()

    def fallback(self, exc):
        self.visible = False
        self.release_display()
        print(
            "Display disabled. Training continues without a window. Ctrl+C to save.",
            type(exc).__name__,
            flush=True,
        )

    def step(self, action):
        start = time.perf_counter()
        obs, reward, win, timeout, info = super().step(action)
        reward = (
            self.reward_for(action, info, win)
            if hasattr(self, "reward_for")
            else reward
        )
        self.total += 1
        episode = len(self.results) + 1
        self.scores.append((self.scores[-1] if self.scores else 0.0) + reward)
        self.heights.append(info["height"] * 100)
        if win or timeout:
            self.wins += int(win)
            self.results.append((win, self.scores[-1]))
            self.writer.writerow(
                [
                    self.total,
                    episode,
                    int(win),
                    self.t,
                    round(self.scores[-1], 3),
                    round(max(0, max(self.heights)), 2),
                ]
            )
            self.log.flush()
        # Draw before SB3 resets a completed episode, preserving the final pose.
        if self.visible and (
            self.speed
            or self.total % 10 == 0
            or self.t == 1
            or win
            or timeout
            or self.total == self.target
        ):
            try:
                self.draw(episode, info, start)
            except (MemoryError, cv2.error, RuntimeError) as exc:
                self.fallback(exc)
        return obs, reward, win, timeout, info

    def draw(self, episode, info, start):
        while True:
            phase = (
                self.mode_label()
                if hasattr(self, "mode_label")
                else (
                    "Random exploration"
                    if self.total <= self.warmup
                    else "SAC learning"
                )
            )
            view = panel(
                self,
                episode,
                phase,
                float(np.linalg.norm(self.delta)) * 100,
                info["grasp"],
            )
            cv2.imshow(TITLE, view)
            delay = (
                1
                if not self.speed
                else max(1, int(50 / self.speed - 1000 * (time.perf_counter() - start)))
            )
            if (
                info["is_success"]
                and self.speed
                and phase in ("Test", "Example policy")
            ):
                delay = 650
            k = cv2.waitKey(40 if self.paused else delay) & 255
            if k in (27, 113) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                self.stop = True
                break
            if k == 32:
                self.paused = not self.paused
            if k == 102:
                self.speed = {1: 2, 2: 0, 0: 0.5, 0.5: 1}[self.speed]
            self.cam.azimuth += 6 * ((k == 100) - (k == 97))
            self.cam.distance = float(
                np.clip(self.cam.distance + 0.12 * ((k == 115) - (k == 119)), 0.4, 5)
            )
            if not self.paused:
                break

    def close(self):
        self.release_display()
        super().close()


class LiveProgress(rl.BaseCallback):
    def _on_step(self):
        return True

    def _on_rollout_end(self):
        # The completed transition has now entered the replay buffer.
        if self.training_env.envs[0].unwrapped.stop:
            raise StopLive()
        if self.num_timesteps % 1000 == 0:
            print(f"{self.num_timesteps:,} steps", flush=True)
        if self.num_timesteps % 5000 == 0 or self.num_timesteps == 500:
            rl.save(self.model, rl.ROOT)


def run(target):
    rl.ROOT.mkdir(parents=True, exist_ok=True)
    policy, memory = rl.ROOT / "policy.zip", rl.ROOT / "memory.pkl"
    if policy.exists() != memory.exists():
        raise SystemExit(
            "Incomplete checkpoint. Keep both policy.zip and memory.pkl together."
        )
    report = rl.ROOT / ("live_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv")
    with report.open("x", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(
            [
                "training_step",
                "session_episode",
                "success",
                "steps",
                "reward",
                "peak_cm",
            ]
        )
        env = LiveLift(target, writer, log)
        try:
            if policy.exists():
                model = rl.SAC.load(policy, env=env, device="cpu")
                model.load_replay_buffer(memory)
                model.get_env().seed(42 + model.num_timesteps)
            else:
                model = rl.new_model(env)
            env.total = model.num_timesteps
            env.warmup = model.learning_starts
            if target <= env.total:
                print(
                    f"Already at {env.total:,} steps. Use a larger --steps target to continue."
                )
                return
            print(
                f"Live training from {env.total:,} to {target:,}. Q saves and exits.",
                flush=True,
            )
            try:
                model.learn(
                    target - env.total,
                    callback=LiveProgress(),
                    reset_num_timesteps=False,
                )
            except (StopLive, KeyboardInterrupt):
                print("Stopping and saving...")
            rl.save(model, rl.ROOT)
        finally:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100000)
    run(parser.parse_args().steps)
