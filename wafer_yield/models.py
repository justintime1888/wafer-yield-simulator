"""Analytic die-yield models. A = die area (cm^2), D0 = defect density (defects/cm^2)."""
import numpy as np


def poisson(A, D0):
    return np.exp(-np.asarray(A * D0, dtype=float))


def murphy(A, D0):
    x = np.asarray(A * D0, dtype=float)
    safe = np.where(x == 0, 1.0, x)
    return np.where(x == 0, 1.0, ((1 - np.exp(-safe)) / safe) ** 2)


def seeds(A, D0):
    return np.exp(-np.sqrt(np.asarray(A * D0, dtype=float)))


def negative_binomial(A, D0, alpha):
    """alpha = clustering parameter; alpha -> inf recovers Poisson, small alpha = heavy clustering."""
    return (1 + np.asarray(A * D0, dtype=float) / alpha) ** -alpha


MODELS = {"poisson": poisson, "murphy": murphy, "seeds": seeds}
