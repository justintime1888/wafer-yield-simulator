"""Wafer yield simulator CLI."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from wafer_yield import cost, models, wafer
from wafer_yield.simulate import simulate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diameter", type=float, default=300, help="wafer diameter, mm")
    p.add_argument("--die", default="10x10", help="die WxH, mm")
    p.add_argument("--edge", type=float, default=3, help="edge exclusion, mm")
    p.add_argument("--scribe", type=float, default=0, help="scribe width, mm")
    p.add_argument("--d0", type=float, default=0.1, help="defects/cm^2")
    p.add_argument("--alpha", type=float, default=2, help="clustering parameter")
    p.add_argument("--wafer-cost", type=float, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=".", help="output folder for PNGs")
    a = p.parse_args()

    w, h = (float(v) for v in a.die.lower().split("x"))
    A = w * h / 100  # cm^2
    rects = wafer.die_grid(a.diameter, w, h, a.edge, a.scribe)
    gross = len(rects)
    R = a.diameter / 2 - a.edge

    def sim(d0, seed):
        return simulate(rects, A, d0, a.alpha, pitch=(w + a.scribe, h + a.scribe), radius=R, seed=seed)

    good, ysim = sim(a.d0, a.seed)
    rows = [
        ("Gross dies", gross),
        ("Gross dies (approx formula)", f"{wafer.dpw_approx(a.diameter, w, h, a.scribe):.1f}"),
        ("Yield: Poisson", f"{float(models.poisson(A, a.d0)):.1%}"),
        ("Yield: Murphy", f"{float(models.murphy(A, a.d0)):.1%}"),
        ("Yield: Seeds", f"{float(models.seeds(A, a.d0)):.1%}"),
        (f"Yield: neg. binomial (a={a.alpha:g})", f"{float(models.negative_binomial(A, a.d0, a.alpha)):.1%}"),
        ("Yield: simulated", f"{ysim:.1%}"),
        ("Good dies (simulated)", int(good.sum())),
        ("Cost per good die", f"${cost.cost_per_good_die(a.wafer_cost, gross, ysim):.2f}"),
        ("Edge loss", f"{cost.edge_loss(a.diameter, w, h, gross):.1%}"),
    ]
    for k, v in rows:
        print(f"{k:<36}{v:>10}")

    os.makedirs(a.out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_patch(Circle((0, 0), a.diameter / 2, fill=False, lw=1.5))
    for (x0, y0, x1, y1), g in zip(rects, good):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#4caf50" if g else "#e53935", ec="white", lw=0.3))
    lim = a.diameter / 2
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
           title=f"Wafer map: {int(good.sum())}/{gross} good ({ysim:.1%}), D0={a.d0:g}, alpha={a.alpha:g}")
    ax.axis("off")
    fig.savefig(os.path.join(a.out, "wafer_map.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    d0s = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, f in models.MODELS.items():
        ax.plot(d0s, f(A, d0s), label=name.capitalize())
    ax.plot(d0s, models.negative_binomial(A, d0s, a.alpha), label=f"Neg. binomial (a={a.alpha:g})")
    pts = np.linspace(0, 1, 11)
    ax.plot(pts, [np.mean([sim(d, s)[1] for s in range(10)]) for d in pts], "ko", ms=4, label="Simulated (10 seeds)")
    ax.set(xlabel="D0 (defects/cm$^2$)", ylabel="Die yield", title=f"Yield vs defect density ({w:g}x{h:g} mm die)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(os.path.join(a.out, "yield_vs_d0.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
