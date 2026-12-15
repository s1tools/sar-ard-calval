"""Phase discontinuity between two bursts (CSLC/GSLC ATBD section 2.2, Equations 8 to 10)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from phase_discontinuities.metadata import SourceMetadata
from phase_discontinuities.params import DiscontinuityParams, WeightingScheme


def coherent_mask(
    coherence_1: NDArray[np.floating], coherence_2: NDArray[np.floating], coher_min: float
) -> NDArray[np.bool_]:
    """
    Mask Omega of the coherent pixels: the coherence of both interferograms is above coher_min.
    NaN coherences (nodata, outside of the overlap) are excluded.
    """
    with np.errstate(invalid="ignore"):
        return (coherence_1 > coher_min) & (coherence_2 > coher_min)


@dataclass(frozen=True)
class PhaseDiscontinuity:
    z: complex
    """Weighted average of the unit complex numbers e^{j dphi} over Omega (Equation 10)."""
    phi_disc: float
    """Phase discontinuity arg(z), in radians, in (-pi, pi]."""
    z_abs: float
    """Modulus |z| of the weighted average (0 to 1), a measure of the dispersion."""
    n_pixels: int
    """Number of pixels of Omega."""
    valid: bool
    """n_pixels >= n_min: the estimate is valid."""

    # The fields below are set by burst_edge.estimate_phase_discontinuity (not compared)
    centered_phase: NDArray[np.float32] | None = field(default=None, compare=False, repr=False)
    """Centered phase (Equation 11) on the overlap grid, NaN outside of Omega."""
    sigma_c: float | None = None
    """Standard deviation of the centered phase over Omega, in radians."""
    passed: bool | None = None
    """Pass/fail flag: valid, |phi_disc| < discontinuity_bias_max and sigma_c < discontinuity_std_max."""
    azimuth_offset_px: float | None = None
    """Equivalent azimuth misregistration (Equation 12) of date 2 with respect to date 1, pixels."""
    azimuth_offset_m: float | None = None
    """The same in meters."""
    ambiguity_band_m: float | None = None
    """Half width of the ambiguity band (Equation 13), in meters."""
    within_band: bool | None = None
    """The KARIOS azimuth offsets of both bursts are within the ambiguity band (information:
    the offset of the phase is de-aliased with them, see ambiguity_cycles); None if not given."""
    ambiguity_cycles: int | None = None
    """Number of ambiguity cycles (2 bands) added to the azimuth offset of the phase to bring it
    to the branch closest to the KARIOS offsets; None without KARIOS offsets."""
    karios_bursts_agree: bool | None = None
    """The KARIOS azimuth offsets of the two bursts differ by less than the ambiguity band (the
    branch chosen is reliable); None without KARIOS offsets."""
    source_metadata: SourceMetadata | None = None
    """Metadata used for the ambiguity band and the conversion to an azimuth offset."""
    karios_comparison: pd.DataFrame | None = field(default=None, compare=False, repr=False)
    """Azimuth offset of date 2 with respect to date 1 (m): KARIOS against phase discontinuity."""


def phase_discontinuity(
    double_difference: NDArray[np.complexfloating],
    mask: NDArray[np.bool_],
    coherence_1: NDArray[np.floating],
    coherence_2: NDArray[np.floating],
    params: DiscontinuityParams,
) -> PhaseDiscontinuity:
    """
    Phase discontinuity phi_disc = arg(z) with z = sum(w e^{j dphi}) / sum(w) over the mask
    Omega (Equation 10), dphi = arg(D) the phase of the double difference D (Equation 9).
    The weights w are 1, |D| or the product of the coherences of the two interferograms
    (params.weighting_scheme). With w = |D|, z = sum(D) / sum(|D|).
    """
    n_pixels = int(mask.sum())
    if n_pixels == 0:
        return PhaseDiscontinuity(complex("nan"), float("nan"), float("nan"), 0, False)
    d = double_difference[mask].astype(np.complex128)
    unit = np.exp(1j * np.angle(d))
    if params.weighting_scheme is WeightingScheme.UNIFORM:
        weights = np.ones(n_pixels)
    elif params.weighting_scheme is WeightingScheme.AMPLITUDE:
        weights = np.abs(d)
    elif params.weighting_scheme is WeightingScheme.COHERENCE:
        weights = coherence_1[mask].astype(np.float64) * coherence_2[mask]
    else:
        raise ValueError(f"Unknown weighting scheme {params.weighting_scheme}")
    z = np.sum(weights * unit) / np.sum(weights)
    return PhaseDiscontinuity(
        z=complex(z),
        phi_disc=float(np.angle(z)),
        z_abs=float(np.abs(z)),
        n_pixels=n_pixels,
        valid=n_pixels >= params.n_min,
    )


def centered_phase(
    double_difference: NDArray[np.complexfloating], mask: NDArray[np.bool_], z: complex
) -> tuple[NDArray[np.float32], float]:
    """
    Centered phase dphi_c(p) = arg(e^{j dphi(p)} conj(z)) (Equation 11): the phase of the double
    difference minus the phase discontinuity, wrapped to (-pi, pi]. Returns the map (NaN
    outside of the mask) and its standard deviation sigma_c over the mask, in radians.
    """
    result = np.full(double_difference.shape, np.nan, dtype=np.float32)
    result[mask] = np.angle(np.exp(1j * np.angle(double_difference[mask])) * np.conj(z))
    return result, float(np.std(result[mask])) if mask.any() else float("nan")


def circular_std(z_abs: float) -> float:
    """
    Circular standard deviation sqrt(-2 ln R) in radians, with R = |z| the modulus of the weighted
    average of the unit complex numbers (mean resultant length). Unlike the standard deviation of
    the centered phase (sigma_c), it does not depend on the wrapping of the phase. 0 for R = 1,
    infinite for R = 0.
    """
    if not 0.0 <= z_abs <= 1.0:
        raise ValueError(f"|z| must be in [0, 1], got {z_abs}")
    return float(np.sqrt(-2.0 * np.log(z_abs))) if z_abs > 0 else float("inf")
