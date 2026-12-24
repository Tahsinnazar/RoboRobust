"""Check whether two simultaneous environments can coexist."""
import traceback

import robosuite as suite


def try_make(label, **kwargs):
    try:
        env = suite.make(**kwargs)
        print(label, "OK")
        return env
    except Exception as exc:
        print(label, "FAIL", type(exc).__name__, exc)
        traceback.print_exc()
        return None


print("=== two Lift, no camera ===")
a = try_make(
    "lift1",
    env_name="Lift",
    robots="Panda",
    has_renderer=False,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    seed=0,
)
b = try_make(
    "lift2",
    env_name="Lift",
    robots="Panda",
    has_renderer=False,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    seed=0,
)
if a is not None:
    a.close()
if b is not None:
    b.close()

print("=== two Door, camera 84 ===")
cfg = dict(
    env_name="Door",
    robots="Panda",
    has_renderer=False,
    has_offscreen_renderer=True,
    use_camera_obs=True,
    camera_heights=84,
    camera_widths=84,
    camera_names="agentview",
    use_object_obs=False,
    seed=1,
)
c = try_make("door1", **cfg)
d = try_make("door2", **cfg)
if c is not None:
    try:
        c.reset()
        print("door1 reset OK")
    except Exception as exc:
        print("door1 reset FAIL", exc)
    c.close()
if d is not None:
    d.close()
