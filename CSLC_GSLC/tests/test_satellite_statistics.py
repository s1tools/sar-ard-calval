import numpy as np
import pandas as pd
import pytest

from phase_discontinuities import satellite_statistics as ss

SATELLITES = {"d0": "A", "d1": "A", "d2": "B", "d3": "B"}
A_TRUE, BIAS = 1.2, 0.3


def make_summary():
    """Pairs with P = 1.2 K + b_j - b_i exactly, b(B) = 0.3, b(A) = 0."""
    rows = []
    for k, (i, j) in enumerate([("d0", "d1"), ("d0", "d2"), ("d1", "d2"), ("d1", "d3"), ("d2", "d3"), ("d0", "d3")]):
        karios = 0.05 * (k + 1)
        bias = lambda d: BIAS if SATELLITES[d] == "B" else 0.0
        phase = A_TRUE * karios + bias(j) - bias(i)
        rows.append(
            dict(
                refdate=i, secdate=j, valid=True, passed=abs(phase) < 0.14, phi_disc_rad=phase * 4,
                sigma_c_rad=1.0 + 0.01 * k, sigma_circ_rad=0.9, z_abs=0.7, n_pixels=1000 + k,
                delta_f_dc_hz=4800.0, azimuth_offset_m=phase, **{ss.KARIOS_COLUMN: karios},
            )
        )
    return pd.DataFrame(rows)


def test_satellite_bias_fit_recovers_the_model():
    fit = ss.satellite_bias_fit(make_summary(), SATELLITES)
    assert fit.slope == pytest.approx(A_TRUE)
    assert fit["bias_B_minus_A_m"] == pytest.approx(BIAS)
    assert fit.rms_m == pytest.approx(0, abs=1e-12)


def test_pair_group_statistics_groups_and_counts():
    table = ss.pair_group_statistics(make_summary(), SATELLITES)
    assert table.loc["all", "n_pairs"] == 6
    assert table.loc["same satellite", "n_pairs"] == 2
    assert table.loc["different satellites", "n_pairs"] == 4
    assert table.loc["A - B", "n_pairs"] == 4
    assert "B - A" not in table.index  # no such pair: no empty row
    assert table.loc["B - B", "n_passed"] == 0  # P = 0.30 m, above the 0.14 m threshold
    assert table.loc["all", "n_passed"] == table.loc["passed", "n_pairs"]
    assert table.loc["all", "n_pixels_min"] == 1000
    # fewer than 3 pairs: no fit; inside a group the bias is constant, so the slope is exact
    assert np.isnan(table.loc["same satellite", "fit_slope"])
    assert table.loc["A - B", "fit_slope"] == pytest.approx(A_TRUE)
    assert table.loc["A - B", "fit_intercept_m"] == pytest.approx(BIAS)


def test_date_satellite_statistics():
    offsets = pd.DataFrame(
        {"date": ["d0", "d1", "d2", "d3"], "offset_m": [0.0, 0.1, 0.5, 0.7], "karios_mean_m": [0.0, 0.1, 0.2, 0.3]}
    )
    table = ss.date_satellite_statistics(offsets, SATELLITES)
    assert table.loc["A", "n_dates"] == 2
    assert table.loc["B", "offset_phase_mean_m"] == pytest.approx(0.6)
    assert np.isnan(table.loc["A", "correlation"])  # fewer than 3 dates
