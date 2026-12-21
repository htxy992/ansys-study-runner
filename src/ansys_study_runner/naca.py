"""NACA 4-digit airfoil coordinates with explicit trailing-edge treatment.

The NACA 4-digit thickness formula leaves the trailing edge open (thickness 0.252 % chord for
a 12 % section) and doesn't say how to close it. This module makes that choice a parameter.

Trailing-edge modes
    sharp      modified last coefficient (-0.1036) so the thickness goes to zero at x = 1
    blunt      original coefficient (-0.1015), open TE closed by a straight segment
    truncated  original coefficient, section cut at x = te_cut, closed by a straight segment
    round      original coefficient, open TE closed by a semicircle (centre at the TE midpoint)

Point spacing along the chord (per side, LE and TE included)
    cosine       clustered at LE and TE
    half_cosine  clustered at LE only
    uniform      equal steps in x
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TE_MODES = ("sharp", "blunt", "truncated", "round")
SPACINGS = ("cosine", "half_cosine", "uniform")

A4_OPEN = -0.1015
A4_CLOSED = -0.1036


@dataclass(frozen=True)
class AirfoilSpec:
    code: str = "2412"
    n_points: int = 120
    spacing: str = "cosine"
    te_mode: str = "blunt"
    te_cut: float = 0.99
    chord: float = 1.0

    def validate(self) -> None:
        if len(self.code) != 4 or not self.code.isdigit():
            raise ValueError(f"NACA code must be 4 digits, got {self.code!r}")
        if self.te_mode not in TE_MODES:
            raise ValueError(f"te_mode must be one of {TE_MODES}")
        if self.spacing not in SPACINGS:
            raise ValueError(f"spacing must be one of {SPACINGS}")
        if not 10 <= self.n_points <= 2000:
            raise ValueError("n_points must be between 10 and 2000")
        if self.te_mode == "truncated" and not 0.8 <= self.te_cut < 1.0:
            raise ValueError("te_cut must be in [0.8, 1.0)")
        if self.chord <= 0:
            raise ValueError("chord must be positive")


def x_stations(n: int, spacing: str, x_end: float = 1.0) -> np.ndarray:
    if spacing == "cosine":
        x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    elif spacing == "half_cosine":
        x = 1.0 - np.cos(np.linspace(0.0, np.pi / 2, n))
    elif spacing == "uniform":
        x = np.linspace(0.0, 1.0, n)
    else:
        raise ValueError(spacing)
    x[0], x[-1] = 0.0, 1.0
    return x * x_end


def thickness(x: np.ndarray, t: float, a4: float) -> np.ndarray:
    return 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 + a4 * x**4)


def camber(x: np.ndarray, m: float, p: float) -> tuple[np.ndarray, np.ndarray]:
    yc = np.zeros_like(x)
    dyc = np.zeros_like(x)
    if m == 0 or p == 0:
        return yc, dyc
    f = x < p
    yc[f] = m / p**2 * (2 * p * x[f] - x[f] ** 2)
    dyc[f] = 2 * m / p**2 * (p - x[f])
    b = ~f
    yc[b] = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x[b] - x[b] ** 2)
    dyc[b] = 2 * m / (1 - p) ** 2 * (p - x[b])
    return yc, dyc


@dataclass
class Airfoil:
    """Upper and lower surface from LE to TE, plus how the TE is closed."""

    spec: AirfoilSpec
    upper: np.ndarray  # (n, 2), LE -> TE
    lower: np.ndarray  # (n, 2), LE -> TE
    te_closure: str    # "point" | "line" | "arc"

    @property
    def te_thickness(self) -> float:
        return float(np.linalg.norm(self.upper[-1] - self.lower[-1]))

    def loop(self) -> np.ndarray:
        """Closed point list upper TE -> LE -> lower TE (LE only once)."""
        return np.vstack([self.upper[::-1], self.lower[1:]])

    def area(self) -> float:
        """Enclosed area, including the TE closure (semicircle for round)."""
        pts = self.loop()
        x, y = pts[:, 0], pts[:, 1]
        a = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        if self.te_closure == "arc":
            a += 0.5 * np.pi * (self.te_thickness / 2) ** 2
        return float(a)


def naca4(spec: AirfoilSpec) -> Airfoil:
    spec.validate()
    m = int(spec.code[0]) / 100.0
    p = int(spec.code[1]) / 10.0
    t = int(spec.code[2:]) / 100.0
    a4 = A4_CLOSED if spec.te_mode == "sharp" else A4_OPEN
    x_end = spec.te_cut if spec.te_mode == "truncated" else 1.0

    x = x_stations(spec.n_points, spec.spacing, x_end)
    yt = thickness(x, t, a4)
    yc, dyc = camber(x, m, p)
    th = np.arctan(dyc)
    upper = np.column_stack([x - yt * np.sin(th), yc + yt * np.cos(th)])
    lower = np.column_stack([x + yt * np.sin(th), yc - yt * np.cos(th)])
    upper[0] = lower[0] = (0.0, 0.0)
    if spec.te_mode == "sharp":
        lower[-1] = upper[-1]
        closure = "point"
    else:
        closure = "arc" if spec.te_mode == "round" else "line"
    return Airfoil(spec, upper * spec.chord, lower * spec.chord, closure)
