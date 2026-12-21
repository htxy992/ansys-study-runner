"""Study definition (TOML): flow, solver, parameter space, fixed values."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

from .flow import Flow

# Defaults for every parameter the pipeline understands. A study overrides some of them
# as fixed values and declares others as variables in [space].
DEFAULTS: dict[str, Any] = {
    # geometry
    "naca": "2412",
    "te_mode": "blunt",
    "n_points": 120,
    "spacing": "cosine",
    "te_cut": 0.99,
    "farfield_radius": 20.0,       # chords
    "span": 0.05,                  # chords, slab mode only
    # mesh
    "method": "quad_dominant",     # quad_dominant | triangles | multizone
    "yplus_target": 1.0,
    "inflation_layers": 25,
    "inflation_growth": 1.15,
    "surface_divisions": 150,      # per side
    "surface_bias": 8.0,
    "te_divisions": 6,
    "farfield_size": 1.0,          # chords
    "growth_rate": 1.1,
}

GEOMETRY_KEYS = ("naca", "te_mode", "n_points", "spacing", "te_cut", "farfield_radius", "span")


@dataclass
class Param:
    name: str
    kind: str                  # float | int | log | choice
    low: float | None = None
    high: float | None = None
    choices: list | None = None

    def from_unit(self, u: float) -> Any:
        """Map u in [0, 1) to a value."""
        if self.kind == "choice":
            return self.choices[min(int(u * len(self.choices)), len(self.choices) - 1)]
        if self.kind == "log":
            return float(math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low))))
        if self.kind == "int":
            return int(min(self.high, math.floor(self.low + u * (self.high - self.low + 1))))
        return float(self.low + u * (self.high - self.low))


@dataclass
class SolverCfg:
    mode: str = "2d"              # 2d | slab
    device: str = "cpu"           # cpu | gpu  (gpu needs mode = slab)
    processes: int = 4
    precision: str = "double"
    gpu_ids: str | None = None
    chunk: int = 100
    max_iterations: int = 3000
    tolerance: float = 1e-4
    loose_tolerance: float = 5e-3   # accept a remaining oscillation of Cl/Cd below 0.5 % (mean is reported)
    timeout_min: float = 60.0


@dataclass
class Study:
    name: str
    description: str = ""
    flow: Flow = field(default_factory=Flow)
    aoa: list[float] = field(default_factory=lambda: [4.0])
    polar: list[float] = field(default_factory=lambda: [-4.0, 0.0, 4.0, 8.0, 12.0, 16.0])
    solver: SolverCfg = field(default_factory=SolverCfg)
    fixed: dict[str, Any] = field(default_factory=dict)
    space: list[Param] = field(default_factory=list)
    doe_samples: int = 60
    cell_limit: int = 1_000_000
    seed: int = 1
    raw: dict = field(default_factory=dict)

    def params(self, values: dict[str, Any]) -> dict[str, Any]:
        p = dict(DEFAULTS)
        p.update(self.fixed)
        p.update(values)
        return p

    def to_json(self) -> dict:
        return self.raw


def load_study(path: str | Path) -> Study:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return study_from_dict(raw)


def study_from_dict(raw: dict) -> Study:
    s = raw.get("study", {})
    flow = Flow(**raw.get("flow", {}))
    solver = SolverCfg(**raw.get("solver", {}))
    if solver.device == "gpu" and solver.mode != "slab":
        raise ValueError('device = "gpu" needs mode = "slab" (the Fluent GPU solver is 3D only)')
    space = []
    for name, spec in raw.get("space", {}).items():
        if name not in DEFAULTS:
            raise ValueError(f"unknown parameter in [space]: {name}")
        if isinstance(spec, list):
            space.append(Param(name, "choice", choices=spec))
        else:
            space.append(Param(name, spec.get("kind", "float"), spec.get("low"), spec.get("high"), spec.get("choices")))
    for k in raw.get("fixed", {}):
        if k not in DEFAULTS:
            raise ValueError(f"unknown parameter in [fixed]: {k}")
    return Study(
        name=s["name"],
        description=s.get("description", ""),
        flow=flow,
        aoa=list(s.get("aoa", [4.0])),
        polar=list(s.get("polar", [-4.0, 0.0, 4.0, 8.0, 12.0, 16.0])),
        solver=solver,
        fixed=dict(raw.get("fixed", {})),
        space=space,
        doe_samples=int(s.get("doe_samples", 60)),
        cell_limit=int(s.get("cell_limit", 1_000_000)),
        seed=int(s.get("seed", 1)),
        raw=raw,
    )
