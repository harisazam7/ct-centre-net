import numpy as np

from ctnet.classical import estimate_shift, sharpness
from ctnet.data import ANGLES, make_sample, random_phantom, reconstruct, sinogram


def test_shapes():
    x, y = make_sample(0)
    assert x.shape == (128, 128) and x.dtype == np.float32
    assert -4 <= y <= 4


def test_centre_error_blurs_image():
    rng = np.random.default_rng(1)
    sino = sinogram(random_phantom(rng), 0.0, rng)
    assert sharpness(reconstruct(sino, 0.0)) > sharpness(reconstruct(sino, 3.0))
    assert sino.shape == (128, len(ANGLES))


def test_classical_recovers_shift():
    rng = np.random.default_rng(2)
    sino = sinogram(random_phantom(rng), 0.0, rng)
    from scipy.ndimage import shift as nd_shift

    shifted = nd_shift(sino, (2.0, 0.0), order=1, mode="nearest")
    assert abs(estimate_shift(shifted) - 2.0) <= 0.5
