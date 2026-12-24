"""
Random number generator helpers shared across robosuite.

The helpers make unseeded fallbacks deterministic when NumPy's global RNG is
seeded by the caller, while explicit seeds or independent generators always
take precedence.
"""

import numpy as np


def seed_from_global_rng(bits=31):
    """Draw a non-negative integer seed from NumPy's global RNG."""
    if not isinstance(bits, (int, np.integer)) or isinstance(bits, bool) or bits < 1:
        raise ValueError("bits must be a positive integer")
    return int(np.random.randint(0, 2**int(bits) - 1))


def resolve_rng(rng=None, seed=None):
    """
    Return a NumPy ``Generator`` suitable for sampling.

    Args:
        rng (None or np.random.Generator): Existing generator to return unchanged.
        seed (None or int): Optional integer seed used when ``rng`` is None.
            When both are None, a seed is drawn from NumPy's global RNG so
            ``np.random.seed(...)`` gives reproducible construction.

    Returns:
        np.random.Generator: Resolved generator.
    """
    if rng is not None and seed is not None:
        raise ValueError("Pass either rng or seed, not both")
    if rng is not None:
        return rng
    if seed is None:
        seed = seed_from_global_rng()
    return np.random.default_rng(int(seed))
