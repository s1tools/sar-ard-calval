"""
Outputs of estimate_phase_discontinuity for a pair of dates (one folder per pair): where they
are, whether a pair is already done with the same inputs (to skip it when the study is run again,
for example on an extended period), and the row of the summary of the pairs, read from the files
(so that the summary of the skipped pairs is the same as the one of the computed pairs).
"""

from __future__ import annotations

import dataclasses
import json
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

from phase_discontinuities.discontinuity import circular_std
from phase_discontinuities.metadata import SourceMetadata
from phase_discontinuities.params import DiscontinuityParams

# files that must be there for a pair to be done (written last: parameters.json)
STATISTICS = "statistics.csv"
PARAMETERS = "parameters.json"
KARIOS_OFFSETS = "karios_azimuth_offsets.csv"
SOURCE_METADATA = "source_metadata.csv"
KARIOS_COMPARISON = "karios_comparison.csv"
# columns added to the statistics of a pair when the format changes: older outputs are redone
REQUIRED_COLUMNS = ("n_omega", "n_min_ok", "phi_disc_rad", "sigma_c_rad", "within_band",
                    "ambiguity_cycles", "karios_bursts_agree", "offset_of")


def pair_directory(output_dir: Path | str, date1: str, date2: str) -> Path:
    """Folder of the outputs of the pair of dates (ISO dates)."""
    return Path(output_dir) / f"{date1}_{date2}"


def params_json(params: DiscontinuityParams) -> str:
    """The parameters of the metric as written in parameters.json."""
    return json.dumps(
        dataclasses.asdict(params),
        default=lambda o: o.value if isinstance(o, Enum) else str(o),
        indent=2,
    )


def pair_is_done(
    pair_dir: Path,
    params: DiscontinuityParams,
    karios_offsets_xy_m: dict[str, tuple[float, float]],
) -> bool:
    """
    The outputs of the pair are complete and were computed with the same parameters and the same
    KARIOS offsets (east, north, in meters, of each burst): the KARIOS offsets change when the
    coregistration is rerun on more dates. The products themselves are not compared.
    """
    files = [STATISTICS, PARAMETERS, KARIOS_OFFSETS, SOURCE_METADATA]
    if not all((pair_dir / name).exists() for name in files):
        return False
    if (pair_dir / PARAMETERS).read_text() != params_json(params):
        return False
    if not set(REQUIRED_COLUMNS) <= set(pd.read_csv(pair_dir / STATISTICS).columns):
        return False
    stored = pd.read_csv(pair_dir / KARIOS_OFFSETS, index_col="burst")
    if set(stored.index) != set(karios_offsets_xy_m):
        return False
    return all(
        np.allclose(stored.loc[burst, ["east_m", "north_m"]].to_numpy(float), offset, rtol=1e-9, atol=1e-12)
        for burst, offset in karios_offsets_xy_m.items()
    )


def read_pair_summary(pair_dir: Path) -> dict:
    """
    Row of the summary of the pairs from the outputs of a pair: statistics of the phase
    discontinuity, KARIOS comparison (karios_m, difference_m and difference_pct_of_band of each
    burst and of their mean), and sigma_c converted to meters (pair_sigma_m: dispersion of the
    pixels, not the std of the pair estimate: a relative quality weight), used by the inversion
    with the azimuth offset of the second date with respect to the first one (azimuth_offset_m).
    """
    stats = pd.read_csv(pair_dir / STATISTICS).iloc[0]
    source = SourceMetadata(**pd.read_csv(pair_dir / SOURCE_METADATA).iloc[0].to_dict())
    row = {
        "refdate": stats.date1,
        "secdate": stats.date2,
        "n_pixels": int(stats.n_omega),
        "valid": bool(stats.n_min_ok),
        "within_band": None if pd.isna(stats.within_band) else bool(stats.within_band),
        "phi_disc_rad": stats.phi_disc_rad,
        "z_abs": stats.z_abs,
        "sigma_c_rad": stats.sigma_c_rad,
        "sigma_circ_rad": circular_std(stats.z_abs) if stats.n_omega else float("nan"),
        "passed": bool(stats.passed),
        "azimuth_offset_m": stats.azimuth_offset_m,
        "ambiguity_band_m": stats.ambiguity_band_m,
        "delta_f_dc_hz": source.delta_f_dc,
        "ambiguity_cycles": None if pd.isna(stats.ambiguity_cycles) else int(stats.ambiguity_cycles),
        "karios_bursts_agree": None if pd.isna(stats.karios_bursts_agree) else bool(stats.karios_bursts_agree),
        "pair_sigma_m": abs(source.phase_to_azimuth_offset(stats.sigma_c_rad)[1]),
    }
    if (pair_dir / KARIOS_COMPARISON).exists():
        comparison = pd.read_csv(pair_dir / KARIOS_COMPARISON, index_col="burst")
        for burst, line in comparison.iterrows():
            for column in ("karios_m", "difference_m", "difference_pct_of_band"):
                row[f"{column}_{burst}"] = line[column]
    return row


def pair_statistics(summary: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """
    Statistics over the pairs of the summary (ATBD Table 2.3): the numbers of pairs (total,
    failed to run, valid with at least n_min pixels, passing the test) and the fraction of pairs
    that pass the test (among all the pairs and among the valid ones), and the distribution
    (count, mean, std, min, quartiles, max) of phi_disc, |phi_disc|, sigma_c, the circular std,
    and the azimuth offset of the valid pairs, one row per quantity.
    """
    columns = ["valid", "passed", "phi_disc_rad", "sigma_c_rad", "sigma_circ_rad", "azimuth_offset_m"]
    data = summary.reindex(columns=columns)  # all the columns are missing if every pair failed
    valid = data.valid.eq(True)
    n_pairs, n_valid, n_passed = len(summary), int(valid.sum()), int(data.passed.eq(True).sum())
    counts = {
        "n_pairs": n_pairs,
        "n_failed_to_run": int(summary["error"].notna().sum()) if "error" in summary else 0,
        "n_valid": n_valid,
        "n_passed": n_passed,
        "fraction_passed": n_passed / n_pairs if n_pairs else float("nan"),
        "fraction_passed_of_valid": n_passed / n_valid if n_valid else float("nan"),
    }
    values = data[valid].drop(columns=["valid", "passed"]).astype(float)
    values.insert(1, "abs_phi_disc_rad", values.phi_disc_rad.abs())
    distributions = values.describe().T
    distributions.index.name = "quantity"
    return counts, distributions
