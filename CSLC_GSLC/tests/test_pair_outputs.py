import dataclasses

import numpy as np
import pandas as pd
import pytest

from phase_discontinuities import pair_outputs
from phase_discontinuities.metadata import SourceMetadata
from phase_discontinuities.params import DiscontinuityParams

PARAMS = DiscontinuityParams()
OFFSETS = {"B1": (-0.26, -0.15), "B2": (-0.29, -0.14)}
SOURCE = SourceMetadata(delta_f_dc=4800.0, azimuth_time_interval=0.0020555563, azimuth_pixel_spacing=14.065)


def write_pair(pair_dir, within_band=True, phi=-1.0, sigma_c=0.8):
    pair_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            dict(
                burst1="B1", burst2="B2", date1="2026-08-03", date2="2026-08-09", n_overlap=100,
                n_omega=80, omega_fraction=0.8, n_min_ok=True, phi_disc_rad=phi, z_abs=0.7,
                sigma_c_rad=sigma_c, bias_ok=False, std_ok=False, passed=False,
                azimuth_offset_px=0.1, azimuth_offset_m=0.22, offset_of="date 2 with respect to date 1", ambiguity_band_m=0.71,
                within_band=within_band, ambiguity_cycles=1, karios_bursts_agree=True, note="",
            )
        ]
    ).to_csv(pair_dir / "statistics.csv", index=False)
    (pair_dir / "parameters.json").write_text(pair_outputs.params_json(PARAMS))
    pd.DataFrame(
        {"east_m": [v[0] for v in OFFSETS.values()], "north_m": [v[1] for v in OFFSETS.values()]},
        index=pd.Index(list(OFFSETS), name="burst"),
    ).to_csv(pair_dir / "karios_azimuth_offsets.csv")
    pd.DataFrame([dataclasses.asdict(SOURCE)]).to_csv(pair_dir / "source_metadata.csv", index=False)
    pd.DataFrame(
        {"karios_m": [0.2, 0.19, 0.195], "difference_m": [-0.02, -0.03, -0.025], "difference_pct_of_band": [-3.0, -4.0, -3.5]},
        index=pd.Index(["B1", "B2", "mean of the bursts"], name="burst"),
    ).to_csv(pair_dir / "karios_comparison.csv")


def test_pair_directory(tmp_path):
    assert pair_outputs.pair_directory(tmp_path, "2026-08-03", "2026-08-09") == tmp_path / "2026-08-03_2026-08-09"


def test_pair_is_done_with_the_same_inputs(tmp_path):
    assert not pair_outputs.pair_is_done(tmp_path / "missing", PARAMS, OFFSETS)
    write_pair(tmp_path / "pair")
    assert pair_outputs.pair_is_done(tmp_path / "pair", PARAMS, OFFSETS)
    # same offsets up to the rounding of the csv
    close = {b: (e * (1 + 1e-12), n) for b, (e, n) in OFFSETS.items()}
    assert pair_outputs.pair_is_done(tmp_path / "pair", PARAMS, close)


def test_pair_is_not_done_if_the_inputs_changed(tmp_path):
    write_pair(tmp_path / "pair")
    other = dataclasses.replace(PARAMS, coher_min=0.8)
    assert not pair_outputs.pair_is_done(tmp_path / "pair", other, OFFSETS)
    moved = {**OFFSETS, "B1": (-0.27, -0.15)}  # the KARIOS offsets changed (more dates inverted)
    assert not pair_outputs.pair_is_done(tmp_path / "pair", PARAMS, moved)
    assert not pair_outputs.pair_is_done(tmp_path / "pair", PARAMS, {"B1": OFFSETS["B1"]})


def test_pair_is_not_done_if_incomplete_or_old_format(tmp_path):
    write_pair(tmp_path / "a")
    (tmp_path / "a" / "parameters.json").unlink()  # written last: the run was interrupted
    assert not pair_outputs.pair_is_done(tmp_path / "a", PARAMS, OFFSETS)
    write_pair(tmp_path / "b")
    stats = pd.read_csv(tmp_path / "b" / "statistics.csv").drop(columns="within_band")
    stats.to_csv(tmp_path / "b" / "statistics.csv", index=False)
    assert not pair_outputs.pair_is_done(tmp_path / "b", PARAMS, OFFSETS)


def test_read_pair_summary(tmp_path):
    write_pair(tmp_path / "pair", phi=-1.0, sigma_c=0.8)
    row = pair_outputs.read_pair_summary(tmp_path / "pair")
    assert (row["refdate"], row["secdate"]) == ("2026-08-03", "2026-08-09")
    assert row["n_pixels"] == 80 and row["valid"] is True and row["within_band"] is True
    assert row["passed"] is False
    assert row["delta_f_dc_hz"] == 4800.0
    # de-aliased offset of the statistics (date 2 with respect to date 1), sigma_c in meters
    assert row["azimuth_offset_m"] == pytest.approx(0.22) and "pair_offset_m" not in row
    assert row["ambiguity_cycles"] == 1 and row["karios_bursts_agree"] is True
    assert row["pair_sigma_m"] == pytest.approx(SOURCE.phase_to_azimuth_offset(0.8)[1])
    assert row["karios_m_B1"] == 0.2 and row["difference_pct_of_band_mean of the bursts"] == -3.5


def test_read_pair_summary_without_comparison(tmp_path):
    write_pair(tmp_path / "pair", within_band=False)
    (tmp_path / "pair" / "karios_comparison.csv").unlink()
    row = pair_outputs.read_pair_summary(tmp_path / "pair")
    assert row["within_band"] is False
    assert not any(k.startswith("karios_m") for k in row)


def test_summary_has_circular_std(tmp_path):
    write_pair(tmp_path / "p")
    row = pair_outputs.read_pair_summary(tmp_path / "p")
    assert row["sigma_circ_rad"] == pytest.approx(np.sqrt(-2 * np.log(0.7)))


def test_circular_std():
    from phase_discontinuities.discontinuity import circular_std

    assert circular_std(1.0) == 0.0
    assert circular_std(np.exp(-np.pi**2 / 50)) == pytest.approx(np.pi / 5)
    assert circular_std(0.0) == float("inf")
    with pytest.raises(ValueError):
        circular_std(1.2)


def test_pair_statistics():
    summary = pd.DataFrame(
        {
            "valid": [True, True, True, False, None],
            "passed": [True, False, True, False, None],
            "phi_disc_rad": [0.1, -1.0, -0.3, 2.0, np.nan],
            "sigma_c_rad": [0.8, 0.9, 1.0, 1.2, np.nan],
            "sigma_circ_rad": [0.7, 0.8, 0.9, 1.1, np.nan],
            "azimuth_offset_m": [0.0, 0.2, -0.1, 0.5, np.nan],
            "error": [None, None, None, None, "ValueError: x"],
        }
    )
    counts, distributions = pair_outputs.pair_statistics(summary)
    assert counts["n_pairs"] == 5 and counts["n_failed_to_run"] == 1 and counts["n_valid"] == 3
    assert counts["n_passed"] == 2
    assert counts["fraction_passed"] == pytest.approx(0.4)
    assert counts["fraction_passed_of_valid"] == pytest.approx(2 / 3)
    assert distributions.loc["phi_disc_rad", "count"] == 3  # the invalid pair is not included
    assert distributions.loc["abs_phi_disc_rad", "max"] == pytest.approx(1.0)
    assert distributions.loc["sigma_c_rad", "mean"] == pytest.approx(0.9)


def test_pair_statistics_when_every_pair_failed():
    summary = pd.DataFrame({"refdate": ["a"], "secdate": ["b"], "error": ["ValueError: x"]})
    counts, distributions = pair_outputs.pair_statistics(summary)
    assert counts["n_valid"] == 0 and counts["n_passed"] == 0
    assert np.isnan(counts["fraction_passed_of_valid"])
    assert (distributions["count"] == 0).all()
