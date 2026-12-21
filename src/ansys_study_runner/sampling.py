"""Which runs to queue: space-filling DOE, systematic refinement (GCI), optimisation batches."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import qmc

from .config import Study


def doe(study: Study, n: int | None = None, seed: int | None = None) -> list[dict[str, Any]]:
    """Latin hypercube over the [space] parameters (scrambled, optimised for space filling)."""
    n = n or study.doe_samples
    if not study.space:
        return [{}]
    sampler = qmc.LatinHypercube(d=len(study.space), seed=seed if seed is not None else study.seed,
                                 optimization="random-cd")
    u = sampler.random(n)
    return [{p.name: p.from_unit(float(x)) for p, x in zip(study.space, row)} for row in u]


def refinement(base: dict[str, Any], levels: int = 4, ratio: float = math.sqrt(2)) -> list[dict[str, Any]]:
    """Systematically refined meshes around one design (level 0 = coarsest).

    Every size scales with the same ratio r per level, as needed for Richardson extrapolation:
    divisions x r, far-field size / r, inflation growth (g - 1) / r with layers x r.
    """
    out = []
    for k in range(levels):
        r = ratio**k
        p = dict(base)
        p["surface_divisions"] = int(round(base["surface_divisions"] * r))
        p["te_divisions"] = max(2, int(round(base["te_divisions"] * r)))
        p["farfield_size"] = base["farfield_size"] / r
        p["inflation_growth"] = 1.0 + (base["inflation_growth"] - 1.0) / r
        p["inflation_layers"] = int(round(base["inflation_layers"] * r))
        p["growth_rate"] = 1.0 + (base["growth_rate"] - 1.0) / r
        p["refinement_level"] = k
        out.append(p)
    return out


def gci(values: list[float], cells: list[int], dim: int = 2, safety: float = 1.25) -> dict[str, float]:
    """Grid Convergence Index (Roache / Celik et al. 2008) from the three finest solutions.

    values/cells ordered coarse -> fine. Returns observed order p, extrapolated value and GCI of the
    finest mesh in percent.
    """
    f3, f2, f1 = values[-3:]
    n3, n2, n1 = cells[-3:]
    h1, h2, h3 = (1.0 / n1) ** (1.0 / dim), (1.0 / n2) ** (1.0 / dim), (1.0 / n3) ** (1.0 / dim)
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0 or e32 == 0:
        return {"p": float("nan"), "extrapolated": f1, "gci_fine_pct": 0.0, "oscillatory": False}
    s = math.copysign(1.0, e32 / e21)
    p = abs(math.log(abs(e32 / e21))) / math.log(r21)
    for _ in range(50):  # fixed-point iteration for unequal refinement ratios
        q = math.log((r21**p - s) / (r32**p - s))
        p = abs(math.log(abs(e32 / e21)) + q) / math.log(r21)
    ext = (r21**p * f1 - f2) / (r21**p - 1.0)
    ea21 = abs((f1 - f2) / f1) if f1 else float("nan")
    gci_fine = safety * ea21 / (r21**p - 1.0)
    return {"p": p, "extrapolated": ext, "gci_fine_pct": 100.0 * gci_fine, "oscillatory": s < 0}


def score(run: dict, ref: dict, w_cells: float = 0.02) -> float:
    """Lower is better: relative error of Cl and Cd vs the reference plus a small cost term."""
    if not run.get("converged") or run.get("cl") is None:
        return float("inf")
    e_cl = abs(run["cl"] - ref["cl"]) / max(abs(ref["cl"]), 1e-3)
    e_cd = abs(run["cd"] - ref["cd"]) / max(abs(ref["cd"]), 1e-5)
    return e_cl + e_cd + w_cells * math.log10(max(run.get("cells") or 1, 1))


def optimise_batch(study: Study, done: list[dict], ref: dict, n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Ask Optuna (TPE) for n new points, given every finished run so far."""
    import optuna
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dists = {}
    for p in study.space:
        if p.kind == "choice":
            dists[p.name] = CategoricalDistribution(p.choices)
        elif p.kind == "int":
            dists[p.name] = IntDistribution(int(p.low), int(p.high))
        else:
            dists[p.name] = FloatDistribution(p.low, p.high, log=p.kind == "log")
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True))
    for r in done:
        params = {k: r["params"][k] for k in dists if k in r["params"]}
        if len(params) != len(dists):
            continue
        val = score(r, ref)
        if not math.isfinite(val):
            val = 10.0
        try:
            st.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=val))
        except ValueError:
            continue
    out = []
    for _ in range(n):
        t = st.ask(dists)
        out.append(dict(t.params))
        st.tell(t, state=optuna.trial.TrialState.FAIL)  # placeholder; real values arrive as runs finish
    return out


def ranking(runs: list[dict], ref: dict | None) -> list[dict]:
    ok = [r for r in runs if r.get("status") == "done" and r.get("converged")]
    if ref:
        return sorted(ok, key=lambda r: score(r, ref))
    return sorted(ok, key=lambda r: r.get("cells") or 1e12)


def as_array(runs: list[dict], key: str) -> np.ndarray:
    return np.array([r.get(key) for r in runs], dtype=float)
