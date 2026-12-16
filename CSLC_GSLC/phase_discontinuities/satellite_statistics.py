"""
Statistics of the phase discontinuities by satellite, for the stacks that mix several satellites
(Sentinel-1A/1B, 1C/1D): metrics of the pairs by group of pairs (all, passing, failing, same
satellite, different satellites, and each combination of the satellites of the two dates),
metrics of the dates by satellite, and the fit of the offsets of the pairs from the phase
discontinuities (P) against the ones from KARIOS (K) with a constant per satellite.

The inputs are the summary of the pairs (summary.csv of the driver, which has the columns
phi_disc_rad, sigma_c_rad, sigma_circ_rad, z_abs, n_pixels, delta_f_dc_hz, passed,
azimuth_offset_m and karios_m_mean of the bursts) and the satellite of each date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KARIOS_COLUMN = "karios_m_mean of the bursts"


def _linear_fit(x: pd.Series, y: pd.Series) -> tuple[float, float, float]:
    """Slope, intercept and correlation of y against x (NaN with fewer than 3 points)."""
    if len(x) < 3:
        return np.nan, np.nan, np.nan
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept), float(np.corrcoef(x, y)[0, 1])


def _group_row(group: pd.DataFrame, fit: bool) -> dict:
    slope, intercept, r = _linear_fit(group.karios_m, group.phase_m) if fit else (np.nan,) * 3
    return {
        "n_pairs": len(group),
        "n_passed": int(group.passed.eq(True).sum()),
        "phi_disc_mean_rad": group.phi_disc_rad.mean(),
        "phi_disc_min_rad": group.phi_disc_rad.min(),
        "phi_disc_max_rad": group.phi_disc_rad.max(),
        "abs_phi_disc_min_rad": group.phi_disc_rad.abs().min(),
        "abs_phi_disc_max_rad": group.phi_disc_rad.abs().max(),
        "sigma_c_mean_rad": group.sigma_c_rad.mean(),
        "sigma_c_min_rad": group.sigma_c_rad.min(),
        "sigma_c_max_rad": group.sigma_c_rad.max(),
        "sigma_circ_mean_rad": group.sigma_circ_rad.mean(),
        "z_abs_mean": group.z_abs.mean(),
        "z_abs_min": group.z_abs.min(),
        "z_abs_max": group.z_abs.max(),
        "n_pixels_min": group.n_pixels.min(),
        "n_pixels_max": group.n_pixels.max(),
        "delta_f_dc_mean_hz": group.delta_f_dc_hz.mean(),
        "offset_phase_mean_m": group.phase_m.mean(),
        "offset_karios_mean_m": group.karios_m.mean(),
        "fit_slope": slope,
        "fit_intercept_m": intercept,
        "correlation": r,
    }


def pair_group_statistics(summary: pd.DataFrame, satellites: dict[str, str]) -> pd.DataFrame:
    """
    One row per group of pairs: all the pairs, the passing and the failing pairs, the pairs of
    two dates acquired by the same satellite or by different satellites, and each combination
    "S1C - S1D" (satellite of the first date - satellite of the second date). The offsets P
    (phase, after de-aliasing) and K (KARIOS, mean of the bursts) are in meters, date j with
    respect to date i, and the fit P = slope K + intercept is given for the same-satellite group and for each combination. Only the valid
    pairs with an offset are used.
    """
    pairs = summary[summary.valid.eq(True) & summary.azimuth_offset_m.notna()].copy()
    pairs["sat_i"] = pairs.refdate.map(satellites)
    pairs["sat_j"] = pairs.secdate.map(satellites)
    pairs["phase_m"] = pairs.azimuth_offset_m
    pairs["karios_m"] = pairs[KARIOS_COLUMN]
    pairs["passed"] = pairs.passed.eq(True)
    same = pairs.sat_i == pairs.sat_j
    # (group, fit): the fit is left empty for the groups that mix combinations of satellites with
    # offsets of opposite signs (a single line through them has no meaning)
    groups = {
        "all": (pairs, False),
        "passed": (pairs[pairs.passed], False),
        "failed": (pairs[~pairs.passed], False),
        "same satellite": (pairs[same], True),
        "different satellites": (pairs[~same], False),
    }
    for (sat_i, sat_j), group in pairs.groupby(["sat_i", "sat_j"]):
        groups[f"{sat_i} - {sat_j}"] = (group, True)
    table = pd.DataFrame(
        {name: _group_row(group, fit) for name, (group, fit) in groups.items() if len(group)}
    ).T
    table.index.name = "group"
    return table


def date_satellite_statistics(offsets: pd.DataFrame, satellites: dict[str, str]) -> pd.DataFrame:
    """
    One row per satellite: number of dates, mean, min and max of the azimuth offsets of the dates
    from the phase discontinuities (offset_m) and from KARIOS (karios_mean_m), and the slope and
    correlation of the first against the second. offsets is azimuth_offsets_per_date.csv.
    """
    rows = {}
    for name, group in offsets.assign(satellite=offsets.date.map(satellites)).groupby("satellite"):
        slope, intercept, r = _linear_fit(group.karios_mean_m, group.offset_m)
        rows[name] = {
            "n_dates": len(group),
            "offset_phase_mean_m": group.offset_m.mean(),
            "offset_phase_min_m": group.offset_m.min(),
            "offset_phase_max_m": group.offset_m.max(),
            "offset_karios_mean_m": group.karios_mean_m.mean(),
            "offset_karios_min_m": group.karios_mean_m.min(),
            "offset_karios_max_m": group.karios_mean_m.max(),
            "fit_slope": slope,
            "fit_intercept_m": intercept,
            "correlation": r,
        }
    table = pd.DataFrame(rows).T
    table.index.name = "satellite"
    return table


def satellite_bias_fit(summary: pd.DataFrame, satellites: dict[str, str]) -> pd.Series:
    """
    Least squares fit of all the pairs by P = a K + b_j - b_i, with a constant b per satellite
    (the first satellite, in alphabetical order, is the reference with b = 0): slope a, the
    constants b (meters, "bias_S1D_minus_S1C_m", ...) and the RMS of the residuals (meters).
    """
    pairs = summary[summary.valid.eq(True) & summary.azimuth_offset_m.notna()]
    names = sorted(set(satellites.values()))
    sat_i, sat_j = pairs.refdate.map(satellites), pairs.secdate.map(satellites)
    design = np.column_stack(
        [pairs[KARIOS_COLUMN].to_numpy()]
        + [(sat_j == s).to_numpy(float) - (sat_i == s).to_numpy(float) for s in names[1:]]
    )
    target = pairs.azimuth_offset_m.to_numpy()
    solution = np.linalg.lstsq(design, target, rcond=None)[0]
    result = {"n_pairs": len(pairs), "slope": solution[0]}
    for name, bias in zip(names[1:], solution[1:]):
        result[f"bias_{name}_minus_{names[0]}_m"] = bias
    result["rms_m"] = float(np.sqrt(np.mean((design @ solution - target) ** 2)))
    return pd.Series(result)
