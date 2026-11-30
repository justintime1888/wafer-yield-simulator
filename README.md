# Wafer Yield Simulator

Models Poisson and negative-binomial defect clustering to compute die yield, cost per good die and edge loss.

- Places rectangular dies on a circular wafer (edge exclusion, optional scribe lanes) and counts gross dies.
- Computes analytic yield with four models.
- Runs a Monte Carlo with spatially clustered defects (Gamma-distributed defect density per patch of dies, Poisson defects per die), with an optional radial edge-density increase.
- Reports cost per good die and edge loss, and plots a wafer map and yield vs defect density.

## Yield models

A = die area (cm²), D0 = defect density (defects/cm²), alpha = clustering parameter.

| Model | Yield |
|---|---|
| Poisson | `exp(-A·D0)` |
| Murphy | `((1 - exp(-A·D0)) / (A·D0))²` |
| Seeds | `exp(-sqrt(A·D0))` |
| Negative binomial | `(1 + A·D0/alpha)^-alpha` |

Negative binomial approaches Poisson as alpha grows and is more optimistic for finite alpha (clustered defects kill fewer dies). Gross dies are also compared with the classic `π·d²/(4·S) − π·d/sqrt(2·S)` approximation.

Cost per good die = wafer cost / (gross dies × yield). Edge loss = 1 − (gross dies × die area) / wafer area.

## Quick start

```
pip install -r requirements.txt
python main.py --diameter 300 --die 10x10 --edge 3 --d0 0.1 --alpha 2 --wafer-cost 10000 --seed 0 --out docs
python -m pytest -q
```

Options: `--scribe` (mm), `--seed`, `--out` (folder for the PNGs).

## Sample output

```
Gross dies                                 616
Gross dies (approx formula)              640.2
Yield: Poisson                           90.5%
Yield: Murphy                            90.6%
Yield: Seeds                             72.9%
Yield: neg. binomial (a=2)               90.7%
Yield: simulated                         91.7%
Good dies (simulated)                      565
Cost per good die                       $17.70
Edge loss                                12.9%
```

![Wafer map](docs/wafer_map.png)
![Yield vs D0](docs/yield_vs_d0.png)

## Layout

- `wafer_yield/models.py` analytic yield models
- `wafer_yield/wafer.py` die grid and gross die count
- `wafer_yield/simulate.py` clustered Monte Carlo
- `wafer_yield/cost.py` cost per good die, edge loss
- `main.py` CLI, `tests/` pytest suite
