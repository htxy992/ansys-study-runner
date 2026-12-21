"""Freestream conditions and first-layer height from a target y+."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Flow:
    re: float = 1.0e6
    chord: float = 1.0
    density: float = 1.225
    viscosity: float = 1.7894e-5
    turbulence_model: str = "sst"        # "sst" | "spalart-allmaras"
    turbulent_intensity: float = 0.001   # 0.1 %
    turbulent_viscosity_ratio: float = 1.0

    @property
    def velocity(self) -> float:
        return self.re * self.viscosity / (self.density * self.chord)

    def components(self, aoa_deg: float) -> tuple[float, float]:
        a = math.radians(aoa_deg)
        return self.velocity * math.cos(a), self.velocity * math.sin(a)

    def first_layer_height(self, yplus: float) -> float:
        """Height of the first cell for a target y+.

        Skin friction from the Schlichting flat-plate correlation at x = chord:
            Cf = (2 log10(Re) - 0.65)^-2.3,  tau_w = 0.5 rho U^2 Cf,  u* = sqrt(tau_w / rho)
            y = y+ mu / (rho u*)
        Fluent evaluates y+ at the cell centroid, so the first cell is 2y high.
        """
        cf = (2.0 * math.log10(self.re) - 0.65) ** -2.3
        tau = 0.5 * self.density * self.velocity**2 * cf
        u_star = math.sqrt(tau / self.density)
        return 2.0 * yplus * self.viscosity / (self.density * u_star)
