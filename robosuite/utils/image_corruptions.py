"""
Camera image corruption utilities for visual robustness research.

These corrupters extend the observable pipeline used by camera sensors. Each
corrupter preserves input shape and dtype, leaves the source array unchanged,
and can draw from an independent ``numpy.random.Generator`` so camera noise
does not disturb environment physics RNGs.

Severity levels follow the 1-5 convention used by ImageNet-C
(Hendrycks and Dietterich, 2019).
"""

from copy import deepcopy

import numpy as np

from robosuite.utils.random_utils import resolve_rng

# ImageNet-C inspired severity tables. Index 0 is unused so severity maps 1-5.
_SEVERITY = {
    "gaussian_noise": (None, 0.04, 0.08, 0.12, 0.18, 0.26),
    "salt_pepper": (None, 0.01, 0.03, 0.05, 0.08, 0.12),
    "occlusion": (None, 0.08, 0.12, 0.18, 0.25, 0.35),
    "motion_blur": (None, 3, 5, 7, 9, 13),
    "low_light": (None, 0.85, 0.70, 0.55, 0.40, 0.25),
    "jpeg": (None, 80, 60, 40, 25, 12),
}

SUPPORTED_CORRUPTIONS = tuple(_SEVERITY.keys())


def _validate_severity(severity):
    if (
        isinstance(severity, bool)
        or not isinstance(severity, (int, np.integer))
        or int(severity) not in (1, 2, 3, 4, 5)
    ):
        raise ValueError("severity must be an integer in {1, 2, 3, 4, 5}")
    return int(severity)


def _as_pair(value, name):
    arr = np.broadcast_to(np.array(value, dtype=float), (2,))
    if np.any(arr <= 0) or np.any(arr > 1):
        raise ValueError("{} must contain fractions in (0, 1]".format(name))
    return arr


class _RandomSource:
    """Adapter so corrupters can use either a Generator or NumPy's global RNG."""

    def __init__(self, rng=None, seed=None):
        if rng is not None and seed is not None:
            raise ValueError("Pass either rng or seed, not both")
        if rng is None and seed is not None:
            rng = np.random.default_rng(seed)
        self.rng = rng

    def random(self, size=None):
        if self.rng is None:
            return np.random.random_sample(size)
        return self.rng.random(size)

    def integers(self, low, high=None, size=None):
        if self.rng is None:
            return np.random.randint(low, high=high, size=size)
        return self.rng.integers(low, high=high, size=size)

    def normal(self, loc=0.0, scale=1.0, size=None):
        if self.rng is None:
            return loc + scale * np.random.randn(*(size if size is not None else ()))
        return self.rng.normal(loc, scale, size=size)


def _copy_image(inp):
    out = np.array(inp, copy=True)
    if out.ndim not in (2, 3):
        raise ValueError("Expected image with shape (H, W) or (H, W, C), got {}".format(out.shape))
    return out


def _restore_dtype(out, dtype):
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(dtype, copy=False)


def _as_float01(img):
    if np.issubdtype(img.dtype, np.integer):
        scale = float(np.iinfo(img.dtype).max)
        return img.astype(np.float32) / scale, scale
    return img.astype(np.float32, copy=False), None


class ImageCorrupter:
    """
    Callable image corrupter with optional episode-level reset.

    Subclasses implement ``apply``. The wrapper copies the input, restores the
    original dtype, and records temporal state used by persistent corruptions.
    """

    def __init__(self, rng=None, seed=None, temporal=False):
        self.random = _RandomSource(rng=rng, seed=seed)
        self.temporal = bool(temporal)
        self._cached = None

    def reset(self):
        """Clear temporally cached corruption parameters."""
        self._cached = None

    def __call__(self, inp):
        src = _copy_image(inp)
        out = self.apply(src)
        if out.shape != src.shape:
            raise RuntimeError("Corrupter changed image shape from {} to {}".format(src.shape, out.shape))
        return _restore_dtype(out, src.dtype)

    def apply(self, img):
        raise NotImplementedError


class GaussianNoiseCorrupter(ImageCorrupter):
    """
    Additive Gaussian noise that preserves image dtype.

    With ``temporal=True``, the sampled noise field is cached (keyed by image
    shape) and reused until :meth:`reset`, producing a temporally consistent
    pixel-noise pattern. With ``temporal=False`` fresh noise is drawn each call.
    """

    def __init__(self, std, mean=0.0, rng=None, seed=None, temporal=False):
        super().__init__(rng=rng, seed=seed, temporal=temporal)
        if std < 0:
            raise ValueError("std must be non-negative")
        self.std = float(std)
        self.mean = float(mean)

    def apply(self, img):
        work, scale = _as_float01(img)
        if self.temporal and self._cached is not None and self._cached.shape == work.shape:
            noise = self._cached
        else:
            noise = self.random.normal(self.mean, self.std, size=work.shape)
            if self.temporal:
                self._cached = noise
        work = work + noise
        if scale is not None:
            return work * scale
        return work


class SaltAndPepperCorrupter(ImageCorrupter):
    """Impulse noise that sets a fraction of pixels to low or high values."""

    def __init__(self, amount, salt_vs_pepper=0.5, low=None, high=None, rng=None, seed=None, temporal=False):
        super().__init__(rng=rng, seed=seed, temporal=temporal)
        if not 0 <= amount <= 1:
            raise ValueError("amount must be in [0, 1]")
        if not 0 <= salt_vs_pepper <= 1:
            raise ValueError("salt_vs_pepper must be in [0, 1]")
        self.amount = float(amount)
        self.salt_vs_pepper = float(salt_vs_pepper)
        self.low = low
        self.high = high

    def apply(self, img):
        out = img
        if self.low is None or self.high is None:
            if np.issubdtype(out.dtype, np.integer):
                info = np.iinfo(out.dtype)
                low = info.min if self.low is None else self.low
                high = info.max if self.high is None else self.high
            else:
                low = 0.0 if self.low is None else self.low
                high = 1.0 if self.high is None else self.high
        else:
            low, high = self.low, self.high

        if self.temporal and self._cached is not None and self._cached.shape == out.shape[:2]:
            draw = self._cached
        else:
            draw = self.random.random(out.shape[:2])
            if self.temporal:
                self._cached = draw

        salt = draw < self.amount * self.salt_vs_pepper
        pepper = (draw >= self.amount * self.salt_vs_pepper) & (draw < self.amount)
        out[salt] = high
        out[pepper] = low
        return out


class OcclusionCorrupter(ImageCorrupter):
    """
    Rectangular occlusion.

    When ``persistent`` or ``temporal`` is True, patch locations and sizes stay
    fixed until :meth:`reset`. Otherwise a new patch is sampled on every call.
    """

    def __init__(
        self,
        min_size,
        max_size=None,
        num_patches=1,
        fill=0,
        persistent=False,
        rng=None,
        seed=None,
        temporal=False,
    ):
        super().__init__(rng=rng, seed=seed, temporal=temporal or persistent)
        self.min_size = _as_pair(min_size, "min_size")
        self.max_size = self.min_size if max_size is None else _as_pair(max_size, "max_size")
        if np.any(self.min_size > self.max_size):
            raise ValueError("min_size must not be larger than max_size")
        if num_patches < 0:
            raise ValueError("num_patches must be non-negative")
        self.num_patches = int(num_patches)
        self.fill = fill
        self.persistent = bool(persistent)

    def _sample_patches(self, height, width):
        patches = []
        for _ in range(self.num_patches):
            frac = self.min_size + (self.max_size - self.min_size) * self.random.random(2)
            patch_h = int(np.clip(np.round(frac[0] * height), 1, height))
            patch_w = int(np.clip(np.round(frac[1] * width), 1, width))
            top = int(self.random.integers(0, height - patch_h + 1))
            left = int(self.random.integers(0, width - patch_w + 1))
            patches.append((top, left, patch_h, patch_w))
        return patches

    def apply(self, img):
        height, width = img.shape[:2]
        size = (height, width)
        if self.temporal and self._cached is not None and self._cached[0] == size:
            patches = self._cached[1]
        else:
            patches = self._sample_patches(height, width)
            if self.temporal:
                self._cached = (size, patches)
        out = img
        for top, left, patch_h, patch_w in patches:
            out[top : top + patch_h, left : left + patch_w] = self.fill
        return out


class MotionBlurCorrupter(ImageCorrupter):
    """Linear motion blur with a configurable kernel size and optional frozen angle."""

    def __init__(self, kernel_size, angle=None, rng=None, seed=None, temporal=False):
        super().__init__(rng=rng, seed=seed, temporal=temporal)
        if kernel_size < 1:
            raise ValueError("kernel_size must be >= 1")
        self.kernel_size = int(kernel_size)
        if self.kernel_size % 2 == 0:
            self.kernel_size += 1
        self.angle = angle

    def _kernel(self, angle):
        import cv2

        kernel = np.zeros((self.kernel_size, self.kernel_size), dtype=np.float32)
        kernel[self.kernel_size // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((self.kernel_size / 2 - 0.5, self.kernel_size / 2 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (self.kernel_size, self.kernel_size))
        kernel_sum = kernel.sum()
        if kernel_sum <= 0:
            kernel[self.kernel_size // 2, self.kernel_size // 2] = 1.0
            kernel_sum = 1.0
        return kernel / kernel_sum

    def apply(self, img):
        import cv2

        if self.kernel_size == 1:
            return img
        if self.angle is not None:
            angle = float(self.angle)
        elif self.temporal and self._cached is not None:
            angle = self._cached
        else:
            angle = float(self.random.random() * 180.0)
            if self.temporal:
                self._cached = angle
        kernel = self._kernel(angle)
        if img.ndim == 2:
            return cv2.filter2D(img, -1, kernel)
        channels = [cv2.filter2D(img[..., c], -1, kernel) for c in range(img.shape[2])]
        return np.stack(channels, axis=-1)


class LowLightCorrupter(ImageCorrupter):
    """Reduce exposure and optionally apply a mild gamma darkening."""

    def __init__(self, brightness, gamma=1.0, rng=None, seed=None, temporal=False):
        super().__init__(rng=rng, seed=seed, temporal=temporal)
        if not 0 < brightness <= 1:
            raise ValueError("brightness must be in (0, 1]")
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        self.brightness = float(brightness)
        self.gamma = float(gamma)

    def apply(self, img):
        work, scale = _as_float01(img)
        work = np.clip(work * self.brightness, 0.0, None)
        if self.gamma != 1.0:
            work = np.power(np.clip(work, 0.0, 1.0 if scale is not None else work.max(initial=1.0)), self.gamma)
        if scale is not None:
            return work * scale
        return work


class JPEGCorrupter(ImageCorrupter):
    """JPEG recompression artifacts. Requires uint8 RGB or grayscale images."""

    def __init__(self, quality, max_quality=None, rng=None, seed=None, temporal=False):
        super().__init__(rng=rng, seed=seed, temporal=temporal)
        max_quality = quality if max_quality is None else max_quality
        if not (1 <= quality <= max_quality <= 100):
            raise ValueError("JPEG quality must satisfy 1 <= quality <= max_quality <= 100")
        self.quality = int(quality)
        self.max_quality = int(max_quality)

    def apply(self, img):
        import cv2

        if img.dtype != np.uint8:
            raise ValueError("JPEG corrupter only supports uint8 images, got {}".format(img.dtype))
        if not (img.ndim == 2 or (img.ndim == 3 and img.shape[2] in (1, 3))):
            raise ValueError("Unsupported image shape {}".format(img.shape))

        if self.quality == self.max_quality:
            quality = self.quality
        elif self.temporal and self._cached is not None:
            quality = self._cached
        else:
            quality = int(self.random.integers(self.quality, self.max_quality + 1))
            if self.temporal:
                self._cached = quality

        is_rgb = img.ndim == 3 and img.shape[2] == 3
        encoded_input = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if is_rgb else img
        ok, buf = cv2.imencode(".jpg", encoded_input, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        flag = cv2.IMREAD_COLOR if is_rgb else cv2.IMREAD_GRAYSCALE
        decoded = cv2.imdecode(buf, flag)
        if is_rgb:
            decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        return decoded.reshape(img.shape)


class CompositeImageCorrupter(ImageCorrupter):
    """Apply a sequence of image corrupters and reset them together."""

    def __init__(self, corrupters, rng=None, seed=None, temporal=False):
        super().__init__(rng=rng, seed=seed, temporal=temporal)
        self.corrupters = list(corrupters)

    def reset(self):
        super().reset()
        for corrupter in self.corrupters:
            if hasattr(corrupter, "reset"):
                corrupter.reset()

    def apply(self, img):
        out = img
        for corrupter in self.corrupters:
            out = corrupter(out)
        return out


def create_gaussian_image_corrupter(std=None, mean=0.0, severity=None, rng=None, seed=None, temporal=False):
    """Create a dtype-preserving Gaussian noise corrupter for camera images."""
    if severity is not None:
        std = _SEVERITY["gaussian_noise"][_validate_severity(severity)]
    if std is None:
        raise ValueError("Provide std or severity")
    return GaussianNoiseCorrupter(std=std, mean=mean, rng=rng, seed=seed, temporal=temporal)


def create_occlusion_corrupter(
    min_size=None,
    max_size=None,
    num_patches=1,
    fill=0,
    persistent=False,
    severity=None,
    rng=None,
    seed=None,
    temporal=False,
):
    """Create a partial or persistent occlusion corrupter."""
    if severity is not None:
        size = _SEVERITY["occlusion"][_validate_severity(severity)]
        min_size = size if min_size is None else min_size
        max_size = size if max_size is None else max_size
    if min_size is None:
        raise ValueError("Provide min_size or severity")
    return OcclusionCorrupter(
        min_size=min_size,
        max_size=max_size,
        num_patches=num_patches,
        fill=fill,
        persistent=persistent,
        rng=rng,
        seed=seed,
        temporal=temporal,
    )


def create_salt_and_pepper_corrupter(
    amount=None, salt_vs_pepper=0.5, low=None, high=None, severity=None, rng=None, seed=None, temporal=False
):
    """Create a salt-and-pepper corrupter for camera images."""
    if severity is not None:
        amount = _SEVERITY["salt_pepper"][_validate_severity(severity)]
    if amount is None:
        raise ValueError("Provide amount or severity")
    return SaltAndPepperCorrupter(
        amount=amount,
        salt_vs_pepper=salt_vs_pepper,
        low=low,
        high=high,
        rng=rng,
        seed=seed,
        temporal=temporal,
    )


def create_motion_blur_corrupter(kernel_size=None, angle=None, severity=None, rng=None, seed=None, temporal=False):
    """Create a motion-blur corrupter."""
    if severity is not None:
        kernel_size = _SEVERITY["motion_blur"][_validate_severity(severity)]
    if kernel_size is None:
        raise ValueError("Provide kernel_size or severity")
    return MotionBlurCorrupter(kernel_size=kernel_size, angle=angle, rng=rng, seed=seed, temporal=temporal)


def create_low_light_corrupter(brightness=None, gamma=1.2, severity=None, rng=None, seed=None, temporal=False):
    """Create a low-lighting corrupter."""
    if severity is not None:
        brightness = _SEVERITY["low_light"][_validate_severity(severity)]
    if brightness is None:
        raise ValueError("Provide brightness or severity")
    return LowLightCorrupter(brightness=brightness, gamma=gamma, rng=rng, seed=seed, temporal=temporal)


def create_jpeg_corrupter(quality=None, max_quality=None, severity=None, rng=None, seed=None, temporal=False):
    """Create a JPEG recompression corrupter."""
    if severity is not None:
        quality = _SEVERITY["jpeg"][_validate_severity(severity)]
    if quality is None:
        raise ValueError("Provide quality or severity")
    return JPEGCorrupter(quality=quality, max_quality=max_quality, rng=rng, seed=seed, temporal=temporal)


def create_image_corrupter(
    corruptions,
    severity=3,
    rng=None,
    seed=None,
    temporal=True,
    persistent_occlusion=False,
):
    """
    Build a composite camera corrupter from named corruptions and a severity.

    Args:
        corruptions (str or sequence of str): One or more of
            ``gaussian_noise``, ``salt_pepper``, ``occlusion``,
            ``motion_blur``, ``low_light``, ``jpeg``.
        severity (int): Shared severity in ``{1, 2, 3, 4, 5}``.
        rng (np.random.Generator): Optional independent RNG.
        seed (int): Optional seed used when ``rng`` is None.
        temporal (bool): Keep all random corruption parameters fixed until reset,
            including Gaussian noise fields, blur angles, JPEG quality draws, and
            occlusion patches.
        persistent_occlusion (bool): Keep occlusion patches fixed until reset even
            when ``temporal=False``.

    Returns:
        CompositeImageCorrupter: callable corrupter
    """
    severity = _validate_severity(severity)
    if isinstance(corruptions, str):
        corruptions = [corruptions]
    unknown = [name for name in corruptions if name not in SUPPORTED_CORRUPTIONS]
    if unknown:
        raise ValueError("Unsupported corruptions: {}".format(", ".join(unknown)))

    # Share one generator so in-place reseeding of a camera RNG remains valid.
    # When neither rng nor seed is supplied, draw a seed from NumPy's global RNG
    # so np.random.seed(...) makes pipeline construction reproducible.
    parent = resolve_rng(rng=rng, seed=seed)

    built = []
    for name in corruptions:
        if name == "gaussian_noise":
            built.append(create_gaussian_image_corrupter(severity=severity, rng=parent, temporal=temporal))
        elif name == "salt_pepper":
            built.append(create_salt_and_pepper_corrupter(severity=severity, rng=parent, temporal=temporal))
        elif name == "occlusion":
            built.append(
                create_occlusion_corrupter(
                    severity=severity,
                    rng=parent,
                    temporal=temporal,
                    persistent=persistent_occlusion or temporal,
                )
            )
        elif name == "motion_blur":
            built.append(create_motion_blur_corrupter(severity=severity, rng=parent, temporal=temporal))
        elif name == "low_light":
            built.append(create_low_light_corrupter(severity=severity, rng=parent, temporal=True))
        elif name == "jpeg":
            built.append(create_jpeg_corrupter(severity=severity, rng=parent, temporal=temporal))
    return CompositeImageCorrupter(built, rng=parent, temporal=temporal)


def severity_table():
    """Return a copy of the severity parameter table."""
    return deepcopy(_SEVERITY)
