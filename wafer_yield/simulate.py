"""Monte Carlo yield with spatially clustered defects."""
import numpy as np


def simulate(rects, die_area_cm2, d0, alpha, patch=3, pitch=None, edge_boost=0.0, radius=None, seed=None):
    """Return (good, yield) for the dies in `rects`.

    The wafer is cut into patch x patch-die cells; each cell gets a Gamma(alpha, 1/alpha)
    (mean 1) defect-density multiplier, so die yield follows the negative binomial model.
    Defects per die ~ Poisson(A * D0 * multiplier * (1 + edge_boost * (r/radius)^2)).
    """
    rng = np.random.default_rng(seed)
    w, h = rects[0, 2] - rects[0, 0], rects[0, 3] - rects[0, 1]
    px, py = pitch if pitch else (w, h)
    cx, cy = (rects[:, 0] + rects[:, 2]) / 2, (rects[:, 1] + rects[:, 3]) / 2
    ix = np.floor(rects[:, 0] / (px * patch)).astype(int)
    iy = np.floor(rects[:, 1] / (py * patch)).astype(int)
    _, cell = np.unique(np.stack([ix, iy], axis=1), axis=0, return_inverse=True)
    cell = cell.ravel()
    lam = die_area_cm2 * d0 * rng.gamma(alpha, 1 / alpha, size=cell.max() + 1)[cell]
    if edge_boost:
        lam = lam * (1 + edge_boost * (np.hypot(cx, cy) / radius) ** 2)
    good = rng.poisson(lam) == 0
    return good, good.mean()
