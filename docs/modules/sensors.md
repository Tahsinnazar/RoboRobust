# Sensors

Sensors are an important aspect of **robosuite**, and encompass an agent's feedback from interaction with the environment. Mujoco provides low-level APIs to directly interface with raw simulation data, though we provide more a more realistic interface via the `Observable` class API to model obtained sensory information.

#### Mujoco-Native Sensors

The simulator generates virtual physical signals as response to a robot's interactions. Virtual signals include images, force-torque measurements (from a force-torque sensor like the one included by default in the wrist of all [Gripper models](../modeling/robot_model.html#gripper-model)), pressure signals (e.g. from a sensor on the robot's finger or on the environment), etc. Raw sensor information (except cameras and joint sensors) can be accessed via the function `get_sensor_measurement` provided the name of the sensor.

Joint sensors provide information about the state of each robot's joint including position and velocity. In MuJoCo these are not measured by sensors, but resolved and set by the simulator as the result of the actuation forces. Therefore, they are not accessed through the common `get_sensor_measurement` function but as properties of the [Robot simulation API](../simulation/robot), i.e., `_joint_positions` and `_joint_velocities`.

Cameras bundle a name to a set of properties to render images of the environment such as the pose and pointing direction, field of view, and resolution. Inheriting from MuJoCo, cameras are defined in the [robot](../modeling/robot_model) and [arena models](../modeling/arena) and can be attached to any body. Images, as they would be generated from the cameras, are not accessed through `get_sensor_measurement` but via the renderer (see below). In a common user pipeline, images are not queried directly; we specify one or several cameras we want to use images from when we create the environment, and the images are generated and appended automatically to the observation dictionary.

#### Observables

**robosuite** provides a realistic, customizable interface via the [Observable](../source/robosuite.utils.html#robosuite.utils.observables.Observable) class API. Observables model realistic sensor sampling, in which ground truth data is sampled (`sensor`), passed through a corrupting function (`corrupter`), and then finally passed through a filtering function (`filter`). Moreover, each observable has its own `sampling_rate` and `delayer` function which simulates sensor delay. While default values are used to instantiate each observable during environment creation, each of these components can be modified by the user at runtime using `env.modify_observable(...)` . Moreover, each observable is assigned a modality, and are grouped together in the returned observation dictionary during the `env.step()` call. For example, if an environment consists of camera observations (RGB, depth, and instance segmentation) and a single robot's proprioceptive observations, the observation dict structure might look as follows:

```python
{
    "frontview_image": np.array(...),                   # this has modality "image"
    "frontview_depth": np.array(...),                   # this has modality "image"
    "frontview_segmentation_instance": np.array(...),   # this has modality "image"
    "robot0_joint_pos": np.array(...),                  # this has modality "robot0_proprio"
    "robot0_gripper_pos": np.array(...),                # this has modality "robot0_proprio"
    "image-state": np.array(...),                       # this is a concatenation of all image observations
    "robot0_proprio-state": np.array(...),              # this is a concatenation of all robot0_proprio observations
}
```

For more information on the vision ground-truth sensors supported, please see the [Renderer](./renderers) section.

Note that for memory efficiency the `image-state` is not returned by default (this can be toggled in `robosuite/macros.py`).

#### Image Corrupters

Besides the scalar and vector corrupters (`create_deterministic_corrupter`, `create_uniform_noise_corrupter`, `create_gaussian_noise_corrupter`), robosuite provides camera corrupters that keep image shape and dtype:

- `create_gaussian_image_corrupter`: additive Gaussian noise that preserves `uint8` images
- `create_salt_and_pepper_corrupter`: impulse noise
- `create_occlusion_corrupter`: partial or persistent rectangular occlusion
- `create_motion_blur_corrupter`: linear motion blur
- `create_low_light_corrupter`: reduced exposure
- `create_jpeg_corrupter`: JPEG recompression with RGB/BGR conversion
- `create_image_corrupter`: composite pipeline with severity levels 1-5 and optional temporal consistency

Each camera can use an independent RNG from `env.get_camera_rng(camera_name)`.
Those camera streams are derived deterministically from the environment seed
and a stable hash of the camera name, so they agree across processes regardless
of `PYTHONHASHSEED` and never consume draws from the physics RNG. Attach a full
pipeline with:

```python
env.set_camera_corruption(
    corruptions=["gaussian_noise", "occlusion", "jpeg"],
    severity=3,
    temporal=True,
    persistent_occlusion=True,
    cameras="agentview",  # str or sequence of camera / <camera>_image names
)
```

Corruptions are applied inside each camera's `Observable`, after rendering and
before any concatenated vision state is built. Every corrupter copies its input,
preserves the image shape and dtype, and leaves the source array unchanged.
Severity levels are 1-5 (ImageNet-C style, increasing severity). With
`temporal=True`, random corruption parameters (including the Gaussian noise
field, salt-and-pepper mask, motion-blur angle, and occlusion patches) stay
fixed until the observable is reset; `persistent_occlusion=True` freezes
occlusion patches even when `temporal=False`. Resetting the environment or
calling `env.reset(seed=...)` clears temporal caches; reseeding also restarts the
per-camera RNG stream. Pass `corruptions=None` to restore the original
uncorrupted images.

#### Reproducible Seeding

`suite.make(..., seed=...)` seeds the environment RNG, object-size sampling, and
placement samplers. When `seed=None`, the environment draws its initial seed
from NumPy's global RNG, so `np.random.seed(...)` before `make()` is reproducible
across fresh interpreter processes. Pass `seed` to `env.reset(seed=...)` (or
`GymWrapper.reset(seed=...)`) to reseed in place before an episode; existing
placement samplers keep referencing the same RNG object. `GymWrapper.reset`
does not mutate NumPy's global RNG. All remaining unseeded fallbacks (for
example `get_size`, `UniformRandomSampler`, `WipeArena`, `HammerObject`,
`Robot.reset`, and `create_image_corrupter`) also derive their generator from
NumPy's global RNG unless an explicit seed or generator is supplied.

Observables can also be used to model sensor corruption and delay; see the
[Sensor Randomization](../algorithms/sim2real.html#sensors) section for
additional information.
