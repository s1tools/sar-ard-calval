"""Parameters of the InSAR phase discontinuity metric (CSLC/GSLC ATBD section 2.2, Table 2.3)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import pi


class WeightingScheme(Enum):
    """Weights w(p) of the average z of the unit complex numbers (ATBD Equation 10)."""

    UNIFORM = "uniform"
    """w = 1."""
    AMPLITUDE = "amplitude"
    """w = |D(p)|, the amplitude of the double difference (Equation 9)."""
    COHERENCE = "coherence"
    """w = product of the coherences of the two interferograms."""


@dataclass(frozen=True)
class DiscontinuityParams:
    # --- parameters of the method
    coher_min: float = 0.7
    """
    gamma_min: coherence threshold of the mask Omega of the coherent pixels (a pixel is kept
    if the coherence of both interferograms is above it). The ATBD gives no value.
    """
    coher_win: tuple[int, int] = (9, 19)
    """
    Window (rows, cols, odd) in pixels of the moving window that estimates the coherence.
    The default is about 90 m x 95 m on the 10 m x 5 m grid of OPERA CSLC-S1.
    """
    weighting_scheme: WeightingScheme = WeightingScheme.COHERENCE
    """Weights w(p) of the average of the unit complex numbers."""
    n_min: int = 1000
    """Nmin: minimum number of pixels in Omega for the estimate to be valid."""

    # --- thresholds of the pass/fail tests
    discontinuity_bias_max: float = pi / 5
    """
    phi_max: max |phi_disc|, the phase discontinuity, in radians (the example value of the
    ATBD, used for the Las Vegas results: pi / 5, i.e. 0.14 m in azimuth).
    """
    discontinuity_std_max: float = pi / 2
    """
    sigma_c,max: max standard deviation of the centered phase, in radians (the example value of
    the ATBD, used for the Las Vegas results: pi / 2).
    """

    def __post_init__(self):
        if not 0 <= self.coher_min <= 1:
            raise ValueError(f"coher_min must be in [0, 1], got {self.coher_min}")
        if len(self.coher_win) != 2 or any(w < 1 or w % 2 == 0 for w in self.coher_win):
            raise ValueError(f"coher_win must be two odd sizes (rows, cols), got {self.coher_win}")
        if self.n_min < 1:
            raise ValueError(f"n_min must be at least 1, got {self.n_min}")
        if self.discontinuity_bias_max <= 0 or self.discontinuity_std_max <= 0:
            raise ValueError("The thresholds of the pass/fail tests must be positive")
