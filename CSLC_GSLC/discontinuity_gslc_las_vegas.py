#!/usr/bin/env python
# coding: utf-8
"""
InSAR phase discontinuities at the burst edges of two consecutive OPERA GSLC (CSLC-S1) bursts
(Las Vegas), second driver. It uses the outputs of the first driver,
coreg_gslc_karios_las_vegas.py (products in input_data, coregistration of each burst with
KARIOS and inversion of the offsets of the images), which must have run before.

Steps: set up the paths and the parameters of the metric, verify that the first driver ran,
download the static layers (CSLC-S1-STATIC) of the bursts, get the offsets of the pairs
(inverted offsets of the images of the first driver) in meters, and estimate the phase
discontinuity at the burst edges (CSLC/GSLC ATBD Table 2.3) of a pair of dates with
phase_discontinuities.burst_edge.estimate_phase_discontinuity: pass/fail flag, the equivalent
azimuth offset (Equation 12, known modulo 2 ambiguity bands, moved to the branch closest to the
KARIOS offsets, so a pair out of the band is not excluded) and its comparison with them.

Run it from the folder of the modules (CSLC_GSLC) with the python of the environment
with KARIOS (karios3-test).
"""

# %%
from datetime import date
from math import pi

import pandas as pd
from IPython import get_ipython
from IPython.display import display
from tqdm import tqdm

from las_vegas_config import config
from coregistration.params import OutputPaths
from coregistration.products import (
    download_products,
    find_cslc_product,
    search_static_products,
    static_product_path,
)
from phase_discontinuities import azimuth
from phase_discontinuities.burst_edge import estimate_phase_discontinuity
from phase_discontinuities.burst_products import BurstProducts, satellite
from phase_discontinuities.inversion import invert_azimuth_offsets
from phase_discontinuities.satellite_statistics import (
    date_satellite_statistics,
    pair_group_statistics,
    satellite_bias_fit,
)
from phase_discontinuities.summary_plots import plot_offsets_per_date, plot_pair_matrix, plot_phi_sigma
from phase_discontinuities.pair_outputs import pair_directory, pair_is_done, pair_statistics, read_pair_summary
from phase_discontinuities.params import DiscontinuityParams, WeightingScheme
from phase_discontinuities.source_metadata import OPERASourceMetadataProvider


def show(table: pd.DataFrame):
    """Display a table in a notebook, print it in a terminal."""
    if get_ipython() is not None:
        display(table)
    else:
        print(table.to_string())


# %% Paths and parameters shared with the first driver (coreg_gslc_karios_las_vegas.py), in
# las_vegas_config.py (configuration "S1C-S1D-2026" or "S1A-S1B-2020"): the folders of its outputs depend on them (the folder of the inversion
# is identified by a hash of the graph parameters)
base_path = config.BASE_PATH
input_data_path = config.INPUT_DATA_PATH
burst_ids = config.BURST_IDS  # the first one is the first in time
graph_params = config.GRAPH_PARAMS

# %% Parameters of the phase discontinuity metric (ATBD 2.2, Table 2.3) and its pass/fail
# thresholds. The coherence threshold, the window, the weights and Nmin define the mask Omega
# of the coherent pixels and the weighted average of the double difference.
discontinuity_params = DiscontinuityParams(
    coher_min=0.7,
    coher_win=(9, 19),  # (rows, cols), about 90 m x 95 m
    weighting_scheme=WeightingScheme.COHERENCE,
    n_min=1000,
    discontinuity_bias_max=pi / 5,  # phi_max, rad (ATBD example: pi / 5)
    discontinuity_std_max=pi / 2,  # sigma_c,max, rad (ATBD example: pi / 2)
)
print(discontinuity_params)

output_paths = {b: OutputPaths(base_path / "output" / b) for b in burst_ids}
inversion_paths = {b: output_paths[b].get_inversion_paths(graph_params) for b in burst_ids}

# %% Verify that the first driver ran: the products, and for each burst the statistics of the
# pairs and the offsets of the images (inversion)
missing = [
    p
    for b in burst_ids
    for p in (inversion_paths[b].stats_per_pair_csv, inversion_paths[b].offsets_per_image_csv)
    if not p.exists()
]
if missing:
    raise FileNotFoundError(
        "Run coreg_gslc_karios_las_vegas.py first (with the same graph parameters). Missing:\n"
        + "\n".join(str(p) for p in missing)
    )

# %% Static layers of the bursts: line-of-sight unit vector (los_east, los_north), local
# incidence angle and layover/shadow mask. There is one static product per burst, not one
# per acquisition: it is downloaded once per burst.
static_results = search_static_products(burst_ids)
print(len(static_results), "static products:", [r.properties["fileID"] for r in static_results])
download_products(static_results, input_data_path)
static_paths = {
    burst_id: static_product_path(input_data_path, static_results, burst_id)
    for burst_id in burst_ids
}

# %% Offsets of the pairs from the coregistration, in meters in the (east, north) frame: the
# offset of a pair (pixels of the grid) is the difference of the inverted offsets of its two
# images (second - first), the same pairs as the graph of the first driver. The pixel sizes
# (5 m x 10 m, rows towards the south) are the ones of the grid of the static layers, which
# estimate_phase_discontinuity checks to be the one of the products.
static_los = {b: azimuth.read_static_los(static_paths[b]) for b in burst_ids}
karios_offsets = {}  # burst_id -> table of the pairs
karios_image_offsets = {}  # burst_id -> inverted offsets of the images (pixels), index: ISO date
for burst_id in burst_ids:
    pair_stats = pd.read_csv(
        inversion_paths[burst_id].stats_per_pair_csv, parse_dates=["refdate", "secdate"]
    )
    per_image = pd.read_csv(
        inversion_paths[burst_id].offsets_per_image_csv, parse_dates=["date"]
    ).set_index("date")
    assert per_image.index.is_unique, "one polarization expected"
    karios_image_offsets[burst_id] = per_image.set_axis(per_image.index.strftime("%Y-%m-%d"))
    ref, sec = per_image.loc[pair_stats.refdate], per_image.loc[pair_stats.secdate]
    table = pd.DataFrame(
        {
            "refdate": pair_stats.refdate.dt.strftime("%Y-%m-%d"),
            "secdate": pair_stats.secdate.dt.strftime("%Y-%m-%d"),
        }
    )
    table["east_m"], table["north_m"] = azimuth.pixel_offsets_to_meters(
        sec.o_x.to_numpy() - ref.o_x.to_numpy(),
        sec.o_y.to_numpy() - ref.o_y.to_numpy(),
        static_los[burst_id].transform,
    )
    karios_offsets[burst_id] = table

pair_columns = ["refdate", "secdate"]
for b in burst_ids[1:]:
    assert karios_offsets[b][pair_columns].equals(karios_offsets[burst_ids[0]][pair_columns]), (
        "The bursts do not have the same pairs"
    )
pairs = karios_offsets[burst_ids[0]][pair_columns]
print(len(pairs), "pairs")

# %% Phase discontinuity of each pair of dates, method of Table 2.3 of the ATBD
# (phase_discontinuities.burst_edge): overlap of the two bursts, interferograms, coherence and
# mask Omega, phase discontinuity, centered phase and sigma_c, pass/fail flag. The azimuth offset
# equivalent to the phase discontinuity (Equation 12) is known modulo 2 ambiguity bands: it is
# moved to the branch closest to the KARIOS offsets (ambiguity_cycles) and compared with them.
# One folder per pair of dates.
output_dir = base_path / "output" / "phase_discontinuities"
source_metadata_provider = OPERASourceMetadataProvider()
FORCE = False  # resumable: the pairs already done with these parameters and KARIOS offsets are skipped
errors = {}  # (refdate, secdate) -> message of the pairs that failed: the other pairs still run
progress = tqdm(pairs.itertuples(index=False), total=len(pairs), desc="Pairs", unit="pair")
for pair_index, (refdate, secdate) in enumerate(progress):
    progress.set_postfix_str(f"{refdate} {secdate}")
    # offset of the second date with respect to the first one estimated with KARIOS, in meters (east, north)
    karios_offsets_xy_m = {
        b: tuple(karios_offsets[b].loc[pair_index, ["east_m", "north_m"]]) for b in burst_ids
    }
    pair_dir = pair_directory(output_dir, refdate, secdate)
    if not FORCE and pair_is_done(pair_dir, discontinuity_params, karios_offsets_xy_m):
        continue  # (counted in the progress bar)
    try:
        # inside the try: a missing or duplicated product of a date only fails its pairs
        burst_products = [
            BurstProducts(
                b,
                find_cslc_product(input_data_path, b, date.fromisoformat(refdate)),
                find_cslc_product(input_data_path, b, date.fromisoformat(secdate)),
            )
            for b in burst_ids
        ]
        estimate_phase_discontinuity(
            *burst_products,
            discontinuity_params,
            output_dir=output_dir,
            karios_offsets_xy_m=karios_offsets_xy_m,
            static_los=static_los,
            source_metadata_provider=source_metadata_provider,
            polarization=config.POLARIZATION,
            save_rasters=False,
            show=False,
        )
    except Exception as error:  # noqa: BLE001 (any failure of a pair is reported, not fatal)
        errors[(refdate, secdate)] = f"{type(error).__name__}: {error}"
        tqdm.write(f"FAILED {refdate} {secdate}: {errors[(refdate, secdate)]}")

# %% Summary of the pairs, from the outputs of each pair (computed now or before); a pair that
# failed only has its error. KARIOS offsets of date 2 with respect to date 1 (same convention as
# Equation 12 and azimuth_offset_m), and their difference with the offset equivalent to the phase
# discontinuity, per burst and mean of the bursts, after the de-aliasing of the offset of the phase.
summary = pd.DataFrame(
    [
        {"refdate": refdate, "secdate": secdate, "error": errors[(refdate, secdate)]}
        if (refdate, secdate) in errors
        else read_pair_summary(pair_directory(output_dir, refdate, secdate))
        for refdate, secdate in pairs.itertuples(index=False)
    ]
)
summary.to_csv(output_dir / "summary.csv", index=False)
show(summary.round(4))

# %% Statistics over the pairs (ATBD Table 2.3): fraction of pairs that pass the test, and
# distribution of phi_disc, sigma_c, the circular std and the azimuth offset of the valid pairs.
counts, distributions = pair_statistics(summary)
print(
    f"{counts['n_passed']} of {counts['n_pairs']} pairs pass the test "
    f"({counts['fraction_passed']:.0%}; {counts['fraction_passed_of_valid']:.0%} of the "
    f"{counts['n_valid']} valid pairs), {counts['n_failed_to_run']} failed to run"
)
pd.Series(counts).to_csv(output_dir / "pair_statistics_counts.csv", header=["value"], index_label="statistic")
distributions.to_csv(output_dir / "pair_statistics_distributions.csv")
show(distributions.round(4))

# %% Inversion of the azimuth offsets of the pairs: offset of each date with respect to a single
# reference date, with the reference index, estimator and weighting of the coregistration
# (las_vegas_config.GRAPH_PARAMS), weighted by sigma_c converted to meters. The offset of the
# pair is the one of the second date with respect to the first one (azimuth_offset_m of the summary,
# Equation 12, same convention as KARIOS), sigma_m is pair_sigma_m (from the Delta_f of each pair).
# The offset of the phase is de-aliased with KARIOS (moved to the branch closest to it, so a pair
# is not excluded when its offset is out of the ambiguity band). Only the pairs with enough pixels
# and an offset (KARIOS offsets available) are used.
usable = summary.valid.eq(True) & summary.azimuth_offset_m.notna()
print(len(summary) - usable.sum(), "pair(s) excluded from the inversion")
print(summary.ambiguity_cycles.fillna(0).ne(0).sum(), "pair(s) with an offset moved by cycles of 2 bands")
disagree = summary[summary.karios_bursts_agree.eq(False)]
if len(disagree):
    print("WARNING: KARIOS offsets of the two bursts differ by more than the band (unreliable branch):")
    print(disagree[["refdate", "secdate"]].to_string(index=False))
valid = summary[usable].rename(columns={"azimuth_offset_m": "offset_m", "pair_sigma_m": "sigma_m"})
offsets_df, residuals_df = invert_azimuth_offsets(valid, config.GRAPH_PARAMS)

# KARIOS: inverted offsets of the images in azimuth (reference date of the same index), mean of the bursts
reference_date = offsets_df.date[config.GRAPH_PARAMS.reference_index]
for b in burst_ids:
    a_east, a_north = azimuth.azimuth_directions(
        static_los[b].los_east, static_los[b].los_north,
        static_los[b].orbit_pass_direction, static_los[b].look_direction,
    )
    direction = azimuth.mean_azimuth_direction(a_east, a_north)
    per_image = karios_image_offsets[b].loc[offsets_df.date]
    east, north = azimuth.pixel_offsets_to_meters(
        per_image.o_x.to_numpy() - per_image.o_x[reference_date],
        per_image.o_y.to_numpy() - per_image.o_y[reference_date],
        static_los[b].transform,
    )
    offsets_df[f"karios_{b}_m"] = azimuth.project(east, north, direction)
offsets_df["karios_mean_m"] = offsets_df[[f"karios_{b}_m" for b in burst_ids]].mean(axis=1)
offsets_df["difference_m"] = offsets_df.offset_m - offsets_df.karios_mean_m
offsets_df.to_csv(output_dir / "azimuth_offsets_per_date.csv", index=False)
residuals_df.to_csv(output_dir / "azimuth_offsets_residuals.csv", index=False)
print("Reference date:", reference_date)
show(offsets_df.round(4))
show(residuals_df.round(4))

# %% Summary plots of the pairs and of the dates: phi_disc against sigma_c with the thresholds,
# azimuth offset of each date (phase discontinuities and KARIOS), matrices of the pairs. The
# satellite of each date (S1C, S1D, ...) is in the name of the products.
satellites = {
    d: satellite(find_cslc_product(input_data_path, burst_ids[0], date.fromisoformat(d)))
    for d in sorted(set(summary.refdate) | set(summary.secdate))
}
show_plots = get_ipython() is not None
plot_phi_sigma(summary, satellites, discontinuity_params, output_dir / "summary_phi_sigma.png", show_plots)
plot_offsets_per_date(offsets_df, satellites, output_dir / "summary_offsets_per_date.png", show_plots)
plot_pair_matrix(summary, satellites, output_dir / "summary_pair_matrix.png", show_plots)

# %% Statistics by satellite (the metrics of the test report), saved as csv in output_dir:
# - statistics_by_pair_group.csv: all the pairs, passing, failing, same satellite, different
#   satellites, and each combination of the satellites of the two dates (number of pairs and of
#   passing pairs, ranges of phi_disc, sigma_c, |z|, number of pixels of Omega, mean offsets of the
#   phase (P) and of KARIOS (K), fit P = slope K + intercept and correlation inside the group)
# - statistics_by_satellite.csv: offsets of the dates by satellite (mean, min, max, fit, correlation)
# - satellite_bias_fit.csv: fit of all the pairs by P = a K + b_j - b_i (constant b per satellite)
by_group = pair_group_statistics(summary, satellites)
by_satellite = date_satellite_statistics(offsets_df, satellites)
bias_fit = satellite_bias_fit(summary, satellites)
by_group.to_csv(output_dir / "statistics_by_pair_group.csv")
by_satellite.to_csv(output_dir / "statistics_by_satellite.csv")
bias_fit.to_csv(output_dir / "satellite_bias_fit.csv", header=["value"], index_label="statistic")
show(by_group.round(4))
show(by_satellite.round(4))
print(bias_fit.round(4).to_string())

# %% Scatter plot of the azimuth offsets of the pairs: KARIOS (mean of the bursts) against phase
# discontinuity (after de-aliasing), one marker per combination of the satellites of the two dates.
# The dashed lines have slope +1 through the centre of each group (the offsets of a group should follow the 1-1 line).
import matplotlib.pyplot as plt
import numpy as np

scatter = summary.assign(
    sat_i=summary.refdate.map(satellites),
    sat_j=summary.secdate.map(satellites),
    karios=summary["karios_m_mean of the bursts"],
    phase=summary.azimuth_offset_m,
).dropna(subset=["karios", "phase"])
satellite_names = sorted(set(satellites.values()))
colors, markers = ["#1f77d4", "#00b388", "#e87aa8", "#f5782f"], ["o", "^", "v", "s"]
combinations = [(a, b) for a in satellite_names for b in satellite_names]
fig, ax = plt.subplots(figsize=(6.5, 6.5))
for (sat_i, sat_j), color, marker in zip(combinations, colors, markers):
    group = scatter[(scatter.sat_i == sat_i) & (scatter.sat_j == sat_j)]
    if len(group) == 0:
        continue
    r = np.corrcoef(group.karios, group.phase)[0, 1] if len(group) > 2 else np.nan
    ax.scatter(group.karios, group.phase, c=color, marker=marker, s=36, edgecolor="white",
               linewidth=0.5, label=f"{sat_i} – {sat_j} ({len(group)}), r = {r:+.2f}")
    x0, y0, d = group.karios.mean(), group.phase.mean(), 0.07
    ax.plot([x0 - d, x0 + d], [y0 - d, y0 + d], color=color, lw=1, ls="--", alpha=0.8)
ax.axhline(0, color="0.6", lw=0.7)
ax.axvline(0, color="0.6", lw=0.7)
ax.grid(alpha=0.3)
# square plot: same extent in x and y (same limits, equal aspect)
half = 1.05 * max(scatter.karios.abs().max(), scatter.phase.abs().max())
ax.set_xlim(-half, half)
ax.set_ylim(-half, half)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("KARIOS azimuth offset of the pair (m, mean of the two bursts)")
ax.set_ylabel("phase discontinuity azimuth offset of the pair (m)")
ax.set_title("Azimuth offsets of the pairs (date j wrt date i)", fontsize=10)
ax.legend(fontsize=8, title="satellites of dates i – j", title_fontsize=8, loc="upper left")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(output_dir / "scatter_pair_offsets.png", dpi=160)
if show_plots:
    plt.show()
plt.close(fig)

# %% Scatter plot of the azimuth offsets of the dates (inversion of the pairs, with respect to the
# reference date): KARIOS (mean of the bursts) against phase discontinuity, one marker per satellite.
# The dashed lines have slope +1 through the centre of each group.
per_date = offsets_df.assign(satellite=offsets_df.date.map(satellites))
fig, ax = plt.subplots(figsize=(6.5, 6.5))
for (name, group), color, marker in zip(per_date.groupby("satellite"), colors, markers):
    r = np.corrcoef(group.karios_mean_m, group.offset_m)[0, 1] if len(group) > 2 else np.nan
    ax.scatter(group.karios_mean_m, group.offset_m, c=color, marker=marker, s=40, edgecolor="white",
               linewidth=0.5, label=f"{name} ({len(group)} dates), r = {r:+.2f}")
    x0, y0, d = group.karios_mean_m.mean(), group.offset_m.mean(), 0.07
    ax.plot([x0 - d, x0 + d], [y0 - d, y0 + d], color=color, lw=1, ls="--", alpha=0.8)
ax.axhline(0, color="0.6", lw=0.7)
ax.axvline(0, color="0.6", lw=0.7)
ax.grid(alpha=0.3)
half = 1.05 * max(per_date.karios_mean_m.abs().max(), per_date.offset_m.abs().max())
ax.set_xlim(-half, half)
ax.set_ylim(-half, half)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel(f"KARIOS azimuth offset of the date (m, mean of the two bursts), wrt {reference_date}")
ax.set_ylabel(f"phase discontinuity azimuth offset of the date (m), wrt {reference_date}")
ax.set_title("Azimuth offsets of the dates", fontsize=10)
ax.legend(fontsize=8, title="satellite of the date", title_fontsize=8, loc="upper left")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(output_dir / "scatter_date_offsets.png", dpi=160)
if show_plots:
    plt.show()
plt.close(fig)
