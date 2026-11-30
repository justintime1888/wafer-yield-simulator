"""Die placement on a circular wafer. All lengths in mm, origin at the wafer centre."""
import math

import numpy as np


def die_grid(diameter, die_w, die_h, edge=3.0, scribe=0.0):
    """Return an (n, 4) array of die rectangles (x0, y0, x1, y1) fully inside the usable radius.

    Dies sit on a grid with pitch (die + scribe); a grid corner is at the wafer centre.
    """
    r = diameter / 2 - edge
    px, py = die_w + scribe, die_h + scribe
    nx, ny = int(r // px) + 1, int(r // py) + 1
    X, Y = np.meshgrid(np.arange(-nx, nx + 1) * px, np.arange(-ny, ny + 1) * py)
    X, Y = X.ravel(), Y.ravel()
    rects = np.stack([X, Y, X + die_w, Y + die_h], axis=1)
    far2 = np.abs(rects[:, [0, 2]]).max(axis=1) ** 2 + np.abs(rects[:, [1, 3]]).max(axis=1) ** 2
    return rects[far2 <= r * r]


def gross_dies(diameter, die_w, die_h, edge=3.0, scribe=0.0):
    return len(die_grid(diameter, die_w, die_h, edge, scribe))


def dpw_approx(diameter, die_w, die_h, scribe=0.0):
    """Classic approximation: pi d^2 / (4 S) - pi d / sqrt(2 S), S = die area incl. scribe."""
    S = (die_w + scribe) * (die_h + scribe)
    return math.pi * diameter**2 / (4 * S) - math.pi * diameter / math.sqrt(2 * S)
