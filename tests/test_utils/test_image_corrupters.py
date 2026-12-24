"""
Unit tests for camera image corrupters.

These tests use synthetic images so they do not require a renderer.
"""

import numpy as np
import pytest

from robosuite.utils.image_corruptions import (
    create_gaussian_image_corrupter,
    create_image_corrupter,
    create_jpeg_corrupter,
    create_low_light_corrupter,
    create_motion_blur_corrupter,
    create_occlusion_corrupter,
    create_salt_and_pepper_corrupter,
)
from robosuite.utils.observables import Observable, sensor


def _gradient_image(h=64, w=96):
    ys, xs = np.mgrid[0:h, 0:w]
    img = np.stack([50 + xs, 60 + ys, 100 + (xs + ys) // 2], axis=-1)
    return img.astype(np.uint8)


def test_gaussian_preserves_shape_dtype_and_input():
    img = _gradient_image()
    ref = img.copy()
    corrupter = create_gaussian_image_corrupter(std=0.1, seed=0)
    out = corrupter(img)
    assert out.shape == img.shape and out.dtype == img.dtype
    assert np.array_equal(img, ref)
    assert not np.array_equal(out, img)


def test_salt_and_pepper_fraction_and_extremes():
    img = _gradient_image(200, 200)
    out = create_salt_and_pepper_corrupter(amount=0.1, salt_vs_pepper=0.25, seed=3)(img)
    salt = np.all(out == 255, axis=-1)
    pepper = np.all(out == 0, axis=-1)
    assert abs(salt.mean() - 0.025) < 0.01
    assert abs(pepper.mean() - 0.075) < 0.01
    assert np.array_equal(create_salt_and_pepper_corrupter(amount=0.0, seed=4)(img), img)


def test_occlusion_partial_and_persistent():
    img = _gradient_image()
    partial = create_occlusion_corrupter(min_size=(0.25, 0.5), fill=0, seed=1)
    out = partial(img)
    covered = np.all(out == 0, axis=-1)
    assert covered.sum() == 16 * 48
    persistent = create_occlusion_corrupter(min_size=0.2, persistent=True, seed=2)
    first = persistent(img)
    second = persistent(img)
    assert np.array_equal(first, second)
    persistent.reset()
    third = persistent(img)
    assert not np.array_equal(first, third)


def test_motion_blur_and_low_light():
    img = _gradient_image()
    blurred = create_motion_blur_corrupter(kernel_size=7, angle=0, seed=0)(img)
    darkened = create_low_light_corrupter(brightness=0.4, gamma=1.0, seed=0)(img)
    assert blurred.shape == img.shape and blurred.dtype == img.dtype
    assert darkened.mean() < img.mean()
    assert not np.array_equal(blurred, img)


def test_jpeg_quality_and_channel_order():
    img = _gradient_image()
    rng = np.random.default_rng(5)
    noisy = np.clip(img.astype(int) + rng.integers(-30, 30, img.shape), 0, 255).astype(np.uint8)
    errs = []
    for quality in (95, 50, 5):
        out = create_jpeg_corrupter(quality)(noisy)
        assert out.shape == noisy.shape and out.dtype == np.uint8
        errs.append(np.abs(out.astype(float) - noisy.astype(float)).mean())
    assert 0 < errs[0] < errs[1] < errs[2]

    red = np.zeros((32, 32, 3), dtype=np.uint8)
    red[..., 0] = 200
    out = create_jpeg_corrupter(90)(red)
    assert out[..., 0].mean() > 180 and out[..., 2].mean() < 20


@pytest.mark.parametrize("shape", [(32, 32), (32, 32, 1)])
def test_jpeg_supports_grayscale_shapes(shape):
    rng = np.random.default_rng(7)
    gray = rng.integers(0, 256, shape, dtype=np.uint8)
    out = create_jpeg_corrupter(60)(gray)
    assert out.shape == shape and out.dtype == np.uint8
    assert not np.array_equal(out, gray)


def test_temporal_consistency_for_every_random_corruption():
    img = _gradient_image()
    builders = [
        lambda temporal: create_gaussian_image_corrupter(severity=3, seed=4, temporal=temporal),
        lambda temporal: create_salt_and_pepper_corrupter(severity=3, seed=4, temporal=temporal),
        lambda temporal: create_occlusion_corrupter(severity=3, seed=4, temporal=temporal),
        lambda temporal: create_motion_blur_corrupter(severity=3, seed=4, temporal=temporal),
        lambda temporal: create_jpeg_corrupter(quality=30, max_quality=80, seed=4, temporal=temporal),
    ]
    for build in builders:
        temporal = build(True)
        first, second = temporal(img), temporal(img)
        assert np.array_equal(first, second)
        temporal.reset()
        assert not np.array_equal(first, temporal(img))

        changing = build(False)
        a, b = changing(img), changing(img)
        assert not np.array_equal(a, b)


def test_temporal_composite_freezes_every_stage():
    img = _gradient_image()
    names = [
        "gaussian_noise",
        "salt_pepper",
        "occlusion",
        "motion_blur",
        "low_light",
        "jpeg",
    ]
    frozen = create_image_corrupter(names, severity=3, seed=12, temporal=True)
    a, b = frozen(img), frozen(img)
    assert np.array_equal(a, b)
    frozen.reset()
    assert not np.array_equal(a, frozen(img))

    fresh = create_image_corrupter(names, severity=3, seed=12, temporal=False)
    assert not np.array_equal(fresh(img), fresh(img))


def test_persistent_occlusion_without_temporal_flag():
    img = _gradient_image()
    corrupter = create_image_corrupter(
        ["occlusion"], severity=3, seed=5, temporal=False, persistent_occlusion=True
    )
    first, second = corrupter(img), corrupter(img)
    assert np.array_equal(first, second)
    corrupter.reset()
    assert not np.array_equal(first, corrupter(img))


def test_unseeded_composite_follows_global_numpy_seed():
    img = _gradient_image()
    np.random.seed(321)
    first = create_image_corrupter(["gaussian_noise", "occlusion"], severity=2, temporal=False)
    np.random.seed(321)
    second = create_image_corrupter(["gaussian_noise", "occlusion"], severity=2, temporal=False)
    np.testing.assert_array_equal(first(img), second(img))


def test_rejects_rng_and_seed_together():
    with pytest.raises(ValueError):
        create_image_corrupter(
            ["gaussian_noise"], rng=np.random.default_rng(1), seed=2
        )


def test_severity_pipeline_is_reproducible_and_temporal():
    img = _gradient_image()
    first = create_image_corrupter(["occlusion", "low_light", "jpeg"], severity=2, seed=11, temporal=True)
    second = create_image_corrupter(["occlusion", "low_light", "jpeg"], severity=2, seed=11, temporal=True)
    a1, a2 = first(img), first(img)
    b1, b2 = second(img), second(img)
    assert np.array_equal(a1, b1)
    assert np.array_equal(a1, a2)
    first.reset()
    # Reset clears temporal caches; a freshly seeded pipeline still matches the first frame.
    replay = create_image_corrupter(["occlusion", "low_light", "jpeg"], severity=2, seed=11, temporal=True)
    assert np.array_equal(replay(img), a1)


def test_independent_rng_does_not_touch_global_numpy():
    img = _gradient_image()
    np.random.seed(123)
    before = np.random.random()
    np.random.seed(123)
    create_gaussian_image_corrupter(std=0.05, rng=np.random.default_rng(0))(img)
    after = np.random.random()
    assert before == after


def test_corrupter_in_observable_pipeline():
    img = _gradient_image()

    @sensor(modality="image")
    def camera(obs_cache):
        return img

    corrupter = create_image_corrupter(["occlusion", "jpeg"], severity=3, seed=7, temporal=True)
    obs = Observable(name="cam_image", sensor=camera, corrupter=corrupter, sampling_rate=20)
    obs.update(timestep=0.05, obs_cache={}, force=True)
    assert obs.obs.shape == img.shape and obs.obs.dtype == np.uint8
    assert not np.array_equal(obs.obs, img)
    obs.reset()
    obs.update(timestep=0.05, obs_cache={}, force=True)
    assert obs.obs.shape == img.shape


def test_rejects_invalid_severity_and_jpeg_input():
    for invalid in (0, 6, True, 3.0):
        with pytest.raises(ValueError):
            create_image_corrupter("gaussian_noise", severity=invalid)
    with pytest.raises(ValueError):
        create_jpeg_corrupter(50)(_gradient_image().astype(np.float32))
