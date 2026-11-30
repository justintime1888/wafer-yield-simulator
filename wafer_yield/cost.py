"""Cost metrics."""
import math


def cost_per_good_die(wafer_cost, gross, yield_frac):
    good = gross * yield_frac
    return math.inf if good <= 0 else wafer_cost / good


def edge_loss(diameter, die_w, die_h, gross):
    """Fraction of the wafer area not covered by full dies (edge exclusion + partial dies)."""
    return 1 - gross * die_w * die_h / (math.pi * diameter**2 / 4)
