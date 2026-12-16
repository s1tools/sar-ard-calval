import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from phase_discontinuities import summary_plots
from phase_discontinuities.burst_products import satellite
from phase_discontinuities.params import DiscontinuityParams

DATES = ["2026-08-03", "2026-08-09", "2026-08-15", "2026-08-21"]
SAT = dict(zip(DATES, ["S1D", "S1C", "S1D", "S1C"]))


def make_summary():
    pairs = [(DATES[i], DATES[j]) for i in range(4) for j in range(i + 1, min(i + 3, 4))]
    rows = [
        dict(refdate=r, secdate=s, phi_disc_rad=0.3 * (k - 2), sigma_c_rad=0.8 + 0.05 * k, passed=k % 2 == 0)
        for k, (r, s) in enumerate(pairs)
    ]
    rows.append(dict(refdate=DATES[0], secdate=DATES[3], error="boom"))  # failed pair: no values
    return pd.DataFrame(rows)


def test_satellite_of_a_product_name():
    assert satellite("OPERA_L2_CSLC-S1_T071-151216-IW1_20260803T135124Z_20261010T180147Z_S1D_VV_v1.1") == "S1D"
    with pytest.raises(ValueError):
        satellite("something.h5")


def test_pair_type():
    assert summary_plots.pair_type(SAT, DATES[0], DATES[1]) == "S1D-S1C"


def test_summary_plots_are_written(tmp_path):
    summary = make_summary()
    offsets = pd.DataFrame({"date": DATES, "offset_m": [0, 0.3, 0, 0.3], "karios_mean_m": [0, 0.1, 0, 0.1]})
    summary_plots.plot_phi_sigma(summary, SAT, DiscontinuityParams(), tmp_path / "a.png")
    summary_plots.plot_offsets_per_date(offsets, SAT, tmp_path / "b.png")
    summary_plots.plot_pair_matrix(summary, SAT, tmp_path / "c.png")
    for name in "abc":
        assert (tmp_path / f"{name}.png").stat().st_size > 5000
