import robosuite as suite
import mujoco
import numpy as np
import cv2
import time

print("Starting Panda Simulation...")

env = suite.make(
    env_name="Lift",
    robots="Panda",
    has_renderer=False,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    hard_reset=False,
    ignore_done=True,
    control_freq=20,
    seed=42
)

obs = env.reset()

model = env.sim.model._model
data = env.sim.data._data

# Lightweight rendering
model.vis.global_.offwidth = 480
model.vis.global_.offheight = 360
model.vis.quality.offsamples = 0
model.vis.quality.shadowsize = 512

renderer = mujoco.Renderer(
    model,
    height=360,
    width=480
)

options = mujoco.MjvOption()
options.geomgroup[0] = 0
options.geomgroup[1] = 1

# Interactive camera
camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE

def reset_camera():
    camera.distance = 2.0
    camera.azimuth = 135
    camera.elevation = -25
    camera.lookat[:] = [-0.15, 0, 1.0]

reset_camera()

window = "RoboSuite | Panda Simulation"

cv2.namedWindow(window, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window, 960, 720)

dragging = False
last_x = 0
last_y = 0

def mouse_control(event, x, y, flags, param):
    global dragging, last_x, last_y

    if event == cv2.EVENT_LBUTTONDOWN:
        dragging = True
        last_x, last_y = x, y

    elif event == cv2.EVENT_LBUTTONUP:
        dragging = False

    elif event == cv2.EVENT_MOUSEMOVE and dragging:
        camera.azimuth -= (x - last_x) * 0.5
        camera.elevation = np.clip(
            camera.elevation + (y - last_y) * 0.5,
            -89, 89
        )
        last_x, last_y = x, y

    elif event == cv2.EVENT_MOUSEWHEEL:
        direction = 1 if flags > 0 else -1
        camera.distance = np.clip(
            camera.distance - direction * 0.15,
            0.3, 6.0
        )

cv2.setMouseCallback(window, mouse_control)

eef_key = next(k for k in obs if k.endswith("_eef_pos"))

paused = False
step = 0
attempt = 1
status = "Starting"

cube = obs["cube_pos"].copy()
target = cube.copy()

print("Simulation ready!")
print("Mouse drag: Rotate")
print("Scroll: Zoom")
print("R: Restart")
print("C: Reset camera")
print("Space: Pause")
print("Q: Quit")

try:
    while True:
        start = time.perf_counter()

        if not paused:
            eef = obs[eef_key]
            action = np.zeros(env.action_dim)

            if step < 60:
                status = "Approaching cube"
                cube = obs["cube_pos"].copy()
                target = cube + [0, 0, 0.12]
                grip = -1

            elif step < 115:
                status = "Lowering gripper"
                target = cube + [0, 0, 0.003]
                grip = -1

            elif step < 150:
                status = "Grasping cube"
                target = cube + [0, 0, 0.003]
                grip = 1

            elif step < 225:
                status = "Lifting cube"
                target = cube + [0, 0, 0.20]
                grip = 1

            elif step < 275:
                lifted = obs["cube_pos"][2] > cube[2] + 0.05
                status = "SUCCESS - Cube lifted" if lifted else "Retrying grasp"
                target = cube + [0, 0, 0.20]
                grip = 1

            elif step < 310:
                status = "Releasing cube"
                grip = -1

            else:
                obs = env.reset()
                cube = obs["cube_pos"].copy()
                step = 0
                attempt += 1
                continue

            error = target - eef

            action[:3] = np.clip(error * 10, -0.5, 0.5)
            action[3:6] = 0
            action[-1] = grip

            obs, reward, done, info = env.step(action)
            step += 1

        renderer.update_scene(
            data,
            camera=camera,
            scene_option=options
        )

        image = renderer.render()
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        cv2.rectangle(image, (0, 0), (480, 45), (25, 25, 25), -1)

        cv2.putText(
            image,
            "PANDA  |  AUTOMATIC MANIPULATION",
            (10, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            image,
            f"Attempt {attempt} | {'Paused' if paused else status}",
            (10, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (100, 255, 150),
            1,
            cv2.LINE_AA
        )

        cv2.imshow(window, image)

        elapsed = time.perf_counter() - start
        delay = max(1, int((0.05 - elapsed) * 1000))
        key = cv2.waitKey(delay) & 0xFF

        if key == ord("q") or key == 27:
            break

        elif key == ord("r"):
            obs = env.reset()
            cube = obs["cube_pos"].copy()
            step = 0
            attempt += 1

        elif key == ord("c"):
            reset_camera()

        elif key == 32:
            paused = not paused

        elif key in (ord("+"), ord("=")):
            camera.distance = max(0.3, camera.distance - 0.15)

        elif key == ord("-"):
            camera.distance = min(6.0, camera.distance + 0.15)

        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break

finally:
    renderer.close()
    cv2.destroyAllWindows()
    env.close()
    print("Simulation closed.")
