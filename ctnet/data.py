"""Synthetic CT data: random phantoms, sinograms, centre-shift errors, FBP reconstructions."""

import numpy as np
from joblib import Parallel, delayed
from scipy.ndimage import shift as nd_shift
from skimage.transform import iradon, radon

N_PIX = 128
ANGLES = np.linspace(0.0, 180.0, 180, endpoint=False)


def random_phantom(rng: np.random.Generator, n: int = N_PIX) -> np.ndarray:
    """Sum of random rotated ellipses inside the field of view (values >= 0)."""
    y, x = np.mgrid[-1 : 1 : complex(0, n), -1 : 1 : complex(0, n)]
    img = np.zeros((n, n))
    for k in range(rng.integers(3, 9)):
        cx, cy = rng.uniform(-0.45, 0.45, 2)
        a, b = rng.uniform(0.05, 0.35, 2)
        phi = rng.uniform(0, np.pi)
        xr = (x - cx) * np.cos(phi) + (y - cy) * np.sin(phi)
        yr = -(x - cx) * np.sin(phi) + (y - cy) * np.cos(phi)
        val = rng.uniform(0.2, 1.0) if k == 0 or rng.random() > 0.3 else -rng.uniform(0.1, 0.4)
        img[(xr / a) ** 2 + (yr / b) ** 2 <= 1] += val
    img = np.clip(img, 0, None)
    img[x**2 + y**2 > 0.85**2] = 0  # stay inside the reconstruction circle
    return img


def sinogram(img: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    sino = radon(img, theta=ANGLES, circle=True)
    return sino + rng.normal(0, noise * sino.max(), sino.shape)


def reconstruct(sino: np.ndarray, centre_shift: float = 0.0) -> np.ndarray:
    """FBP assuming the rotation axis is `centre_shift` pixels away from the true one.

    Shifting the detector axis of the sinogram is equivalent to a rotation-centre error
    in parallel-beam geometry."""
    s = nd_shift(sino, (centre_shift, 0.0), order=1, mode="nearest") if centre_shift else sino
    return iradon(s, theta=ANGLES, circle=True, filter_name="ramp")


def normalise(img: np.ndarray) -> np.ndarray:
    return ((img - img.mean()) / (img.std() + 1e-8)).astype(np.float32)


def make_sample(seed: int, max_shift: float = 4.0, noise: float = 0.005):
    rng = np.random.default_rng(seed)
    phantom = random_phantom(rng)
    delta = rng.uniform(-max_shift, max_shift)
    rec = reconstruct(sinogram(phantom, noise, rng), delta)
    return normalise(rec), np.float32(delta)


def make_dataset(n: int, seed0: int = 0, n_jobs: int = -1, **kw):
    """Returns X (n, 1, 128, 128) float32 and y (n,) shift in pixels."""
    out = Parallel(n_jobs=n_jobs)(delayed(make_sample)(seed0 + i, **kw) for i in range(n))
    X = np.stack([o[0] for o in out])[:, None]
    y = np.array([o[1] for o in out], dtype=np.float32)
    return X, y


def make_test_case(seed: int, max_shift: float = 4.0, noise: float = 0.005):
    """Like make_sample, but also returns the mis-centred sinogram and the true phantom."""
    rng = np.random.default_rng(seed)
    phantom = random_phantom(rng)
    delta = rng.uniform(-max_shift, max_shift)
    sino = sinogram(phantom, noise, rng)
    shifted = nd_shift(sino, (delta, 0.0), order=1, mode="nearest")
    rec = reconstruct(shifted)
    return normalise(rec), np.float32(delta), shifted, phantom
