"""Classical baseline: search the centre shift that gives the sharpest reconstruction."""

import numpy as np

from .data import reconstruct


def sharpness(img: np.ndarray) -> float:
    gy, gx = np.gradient(img)
    return float(np.mean(gx**2 + gy**2))


CANDIDATES = np.arange(-5, 5.01, 0.25)


def estimate_shift(sino: np.ndarray, candidates: np.ndarray = CANDIDATES) -> float:
    """Return the shift c whose correction (-c) gives the sharpest image (grid search)."""
    scores = [sharpness(reconstruct(sino, -c)) for c in candidates]
    return float(candidates[int(np.argmax(scores))])
