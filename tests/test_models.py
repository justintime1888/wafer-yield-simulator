import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from wafer_yield import cost, models, wafer  # noqa: E402
from wafer_yield.simulate import simulate  # noqa: E402

ALL = [models.poisson, models.murphy, models.seeds, lambda A, D0: models.negative_binomial(A, D0, 2)]


@pytest.mark.parametrize("f", ALL)
def test_zero_defects_gives_full_yield(f):
    assert f(1.0, 0.0) == pytest.approx(1.0)
    assert f(0.0, 0.5) == pytest.approx(1.0)


def test_nb_tends_to_poisson():
    assert models.negative_binomial(1.0, 0.5, 1e6) == pytest.approx(models.poisson(1.0, 0.5), abs=1e-4)


@pytest.mark.parametrize("alpha", [0.5, 1, 2, 10])
def test_nb_at_least_poisson(alpha):
    assert models.negative_binomial(1.0, 0.5, alpha) >= models.poisson(1.0, 0.5)


def test_known_values():
    assert models.poisson(1, 1) == pytest.approx(math.exp(-1))
    assert models.seeds(4, 1) == pytest.approx(math.exp(-2))
    assert models.murphy(1, 1) == pytest.approx((1 - math.exp(-1)) ** 2)


def test_gross_dies_300mm():
    n = wafer.gross_dies(300, 10, 10, edge=3)
    # Edge loss makes the exact count smaller than the pure area bound pi*r^2/S (usable r = 147)...
    assert n < math.pi * 147**2 / 100
    # ...and it agrees with the classic approximation (usable diameter 294) within 2%.
    assert abs(n - wafer.dpw_approx(294, 10, 10)) / n < 0.02
    rects = wafer.die_grid(300, 10, 10, edge=3)
    far = np.hypot(np.abs(rects[:, [0, 2]]).max(1), np.abs(rects[:, [1, 3]]).max(1))
    assert far.max() <= 147 + 1e-9


def test_scribe_reduces_dies():
    assert wafer.gross_dies(300, 10, 10, 3, scribe=0.1) < wafer.gross_dies(300, 10, 10, 3)


def test_monte_carlo_matches_negative_binomial():
    rects = wafer.die_grid(300, 10, 10, 3)
    ys = [simulate(rects, 1.0, 0.1, 2, radius=147, seed=s)[1] for s in range(100)]
    assert abs(np.mean(ys) - models.negative_binomial(1.0, 0.1, 2)) < 0.02


def test_edge_boost_lowers_yield():
    rects = wafer.die_grid(300, 10, 10, 3)
    base = np.mean([simulate(rects, 1.0, 0.1, 2, radius=147, seed=s)[1] for s in range(30)])
    edgy = np.mean([simulate(rects, 1.0, 0.1, 2, edge_boost=2, radius=147, seed=s)[1] for s in range(30)])
    assert edgy < base


def test_cost():
    assert cost.cost_per_good_die(10000, 500, 0.8) == pytest.approx(25.0)
    assert cost.cost_per_good_die(10000, 500, 0) == math.inf
    assert cost.edge_loss(100, 10, 10, 0) == pytest.approx(1.0)
    assert 0 < cost.edge_loss(300, 10, 10, wafer.gross_dies(300, 10, 10, 3)) < 0.15
