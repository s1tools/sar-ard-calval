#!/usr/bin/env python
# coding: utf-8
"""
Coregistration validation of OPERA GSLC (CSLC-S1) products on a redundant graph
(CSLC/GSLC CalVal plan section 4.1, ATBD section 2.1.2), for two consecutive bursts of the
same swath (Las Vegas), the first step of the validation of the InSAR phase discontinuities
at the burst edges. Same pipeline as coreg_gslc_karios.py, run once per burst, on the dates
where all the bursts are available.

Steps: download the products, build the redundant graph, preprocess the images, run
KARIOS on each pair, invert the graph to get the offset of each image with respect to
a reference, apply the pass/fail tests, and plot the offsets.

The baseline run of CSLC_GSLC_test_report.odt is K = 3, the L1 estimator (linear
programming) with the inverse standard deviation weights, and the block scope; the images
are preprocessed with the zoom of 2, the Gaussian filter and the decimation. The cells
"Report" print the tables and show the figures of the report from the outputs of the run.
Run it from the folder of the modules (CSLC_GSLC) with the python of the
environment with KARIOS.
"""

# %%
import logging
import warnings
from collections import Counter
from enum import Enum
from pathlib import Path

from las_vegas_config import config
from coregistration.graph import Graph, build_redundant_edges, compute_consec_temporal_separation
from coregistration.grid import get_common_grid
from coregistration.inversion_run import run_inversion
from coregistration.karios_run import run_karios
from coregistration.params import (
    ImagePreprocessingParams,
    InputParams,
    IntermediatePaths,
    KariosParams,
    OutputPaths,
    PassFailParams,
)
from coregistration.preprocessing import (
    build_edge_masks,
    check_preprocessing_done,
    image_zoom,
    preprocess_nodes,
)
from coregistration.products import (
    build_nodes,
    download_products,
    search_products,
    select_products,
)

# Silence the KARIOS warnings (logging, they show the absolute paths), the GDAL
# FutureWarning on the exceptions and the empty legend warning of the KARIOS plots.
# Errors are still shown.
logging.getLogger("karios").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*UseExceptions.*", category=FutureWarning)
warnings.filterwarnings(
    "ignore", message="No artists with labels found to put in legend", category=UserWarning
)

# %% Steps to run
# "invert" includes the aggregation of the KARIOS results, the plots and the stack-level
# summary (fast), and ends with the pass/fail checks. The search of the products and the
# graph always run (fast, and needed by the other steps).
class Step(Enum):
    DOWNLOAD = "download"
    PREPROCESS = "preprocess"
    KARIOS = "karios"
    INVERT = "invert"


# Steps to run, e.g. {Step.INVERT} to only redo the inversion and the plots
STEPS = set(Step)
# Recompute the preprocessing and KARIOS outputs even if they already exist.
# Warning: forcing the preprocessing does not invalidate the KARIOS results (the
# preprocessing markers do not depend on the pixel values). After a forced
# preprocessing, force KARIOS too (Step.PREPROCESS and Step.KARIOS in STEPS, FORCE=True).
FORCE = False  # resumable: the pairs already done are skipped when the dates are extended
# Use the azimuth carrier phase and the flattening phase of the products to unflatten and
# deramp the complex backscatter, then zoom, detect, filter and decimate it (see
# ImagePreprocessingParams.zoom and .sigma). False: plain amplitude, intensity or dB of the
# complex backscatter, for the products that do not have these two layers.
USE_PHASE_LAYERS = True

# %% Paths and parameters shared with discontinuity_gslc_las_vegas.py (las_vegas_config.py: configuration "S1C-S1D-2026" or "S1A-S1B-2020")
base_path = config.BASE_PATH
input_data_path = config.INPUT_DATA_PATH

# %% Search the OPERA GSLC (CSLC) products of two consecutive bursts of the same swath
site = config.SITE
burst_ids = config.BURST_IDS

results = search_products(
    burst_ids,
    start=config.START,
    end=config.END,
    max_results=250,
)
# one product per burst and date (latest version), and only the dates with all the bursts
results = select_products(results, burst_ids)
if Step.DOWNLOAD in STEPS:
    download_products(results, input_data_path)

# %% Input parameters
input_params = InputParams(
    # decimate=True: the zoomed detected image is filtered (Gaussian, sigma in zoomed pixels)
    # and decimated back to the original grid, so that KARIOS runs on the grid of the products
    # (decimate=False would keep the zoomed images, with the KARIOS pixel parameters in zoomed pixels)
    img_preprocessing_params=ImagePreprocessingParams(
        scale="amplitude", percentile=1, as_uint8=True, zoom=2, sigma=0.75, decimate=True
    ),
    # one inversion (own folder summary/inversion_summary_{hash}) per graph parameters
    graph_params_list=(config.GRAPH_PARAMS,),
    pass_fail_params=PassFailParams(),
    karios_params=KariosParams(),
)
graph_params_list = input_params.graph_params_list

all_nodes = build_nodes(results, input_data_path, use_phase_layers=USE_PHASE_LAYERS)
# the files of the pipeline are named by burst and date: one product per burst and date
assert len({node.short_id for node in all_nodes}) == len(all_nodes), (
    "Several products have the same burst and date"
)


# %% Coregistration of each burst: its own graph, KARIOS runs and inversions
# The bursts are different images (own grid, own graph): they are processed independently,
# on the same dates.
runs = {}  # burst_id -> (nodes, output_paths, inversions)
for burst_id in burst_ids:
    nodes = [node for node in all_nodes if node.burst_id == burst_id]
    tracks = {node.track for node in nodes}
    assert len(tracks) == 1, f"{burst_id}: this script only handles a single track, got {tracks}"
    print(burst_id, len(nodes), "products")
    # check that the temporal separation is reasonable.
    print(Counter(compute_consec_temporal_separation(nodes)))

    # the matching points of KARIOS are divided by this factor to get pixels of the grid
    karios_image_zoom = image_zoom(nodes, input_params.img_preprocessing_params)

    # Construct the redundant graph of each graph parameters: each product is connected to
    # its K next neighbors. Preprocessing and KARIOS run on the pairs of all the graphs (the
    # pairs that are already done are skipped).
    graphs = []
    for graph_params in graph_params_list:
        assert graph_params.reference_index < len(nodes), "reference_index out of range"
        graphs.append(Graph(nodes, build_redundant_edges(len(nodes), graph_params.K)))
        print(f"K={graph_params.K}: {len(graphs[-1].edges)} pairs")

    # Verify that all products of the burst have the same geometry/Grid
    grid = get_common_grid(nodes)

    intermediate_paths = IntermediatePaths(base_path / "intermediate_data" / burst_id)
    output_paths = OutputPaths(base_path / "output" / burst_id)

    # Prepare KARIOS input: preprocessed images and masks of the pairs
    if Step.PREPROCESS in STEPS:
        for graph in graphs:
            preprocess_nodes(
                graph, grid, input_params.img_preprocessing_params, intermediate_paths, force=FORCE
            )
            build_edge_masks(graph, intermediate_paths, force=FORCE)

    # The steps that use the preprocessed images must not run on images that are missing or
    # made with other parameters (e.g. after a change of parameters with the step skipped)
    if STEPS & {Step.KARIOS, Step.INVERT}:
        for graph in graphs:
            check_preprocessing_done(
                graph, input_params.img_preprocessing_params, intermediate_paths
            )

    # Run KARIOS on each pair
    if Step.KARIOS in STEPS:
        for graph in graphs:
            run_karios(
                graph, intermediate_paths, output_paths, input_params.karios_params, force=FORCE
            )

    # Invert each redundant graph, in its own folder summary/inversion_summary_{hash}
    # (graph_params.json inside): aggregation of the KARIOS results, offsets, plots and
    # stack-level summary
    inversions = []
    if Step.INVERT in STEPS:
        for graph, graph_params in zip(graphs, graph_params_list):
            inversions.append(
                run_inversion(
                    graph,
                    graph_params,
                    grid,
                    intermediate_paths,
                    output_paths,
                    input_params.pass_fail_params,
                    input_params.karios_params,
                    burst_id,
                    image_zoom=karios_image_zoom,
                )
            )
    runs[burst_id] = (nodes, output_paths, inversions)

# %% Report imports
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython import get_ipython

# KARIOS selects the non-interactive Agg backend when it is imported: in a notebook, show
# the figures inline again (nothing to do in a script)
if get_ipython() is not None:
    get_ipython().run_line_magic("matplotlib", "inline")


def show_image(path, figsize):
    fig = plt.figure(figsize=figsize)
    plt.imshow(mpimg.imread(path))
    plt.axis("off")
    fig.tight_layout()
    plt.show()


# Polarization of the offset maps to show
MAP_POL = "VV"

# %% Report: per burst, statistics of the pairs, of the inversion (offsets of the images
# w.r.t. the median image and residuals of the arcs, in pixels) and figures
for burst_id, (nodes, output_paths, _) in runs.items():
    inversion_paths = output_paths.get_inversion_paths(graph_params_list[0])
    print(f"===== {burst_id} =====")
    pairs = pd.read_csv(inversion_paths.stats_per_pair_csv)
    pair_statistics = pd.Series(
        {
            "n_pairs": len(pairs),
            "mean_x": pairs.mean_x.mean(),
            "mean_y": pairs.mean_y.mean(),
            "max_abs_x": pairs.mean_x.abs().max(),
            "max_abs_y": pairs.mean_y.abs().max(),
            "std_x mean": pairs.std_x.mean(),
            "std_y mean": pairs.std_y.mean(),
            "std_x max": pairs.std_x.max(),
            "std_y max": pairs.std_y.max(),
            "n_points mean": pairs.n_points.mean(),
            "pass": f"{pairs.Pass.sum()} / {len(pairs)}",
        }
    )
    # pair of the largest absolute mean offset in x and in y (the pair shown in the figures of the report)
    for axis in ("x", "y"):
        worst = pairs.loc[pairs[f"mean_{axis}"].abs().idxmax()]
        pair_statistics[f"max_abs_{axis} pair"] = f"{worst.refdate} - {worst.secdate}"
    print("Offsets of the pairs (pixels)")
    print(pair_statistics.to_string())
    # saved next to the stats of the inversion: inversion_summary_<hash>/pair_statistics.csv
    pair_statistics.to_csv(
        inversion_paths.inversion_dir / "pair_statistics.csv", header=["value"], index_label="statistic"
    )

    summary = pd.read_csv(inversion_paths.stats_summary_csv).iloc[0]
    print("Inversion (pixels)")
    print(
        summary[
            ["n_images", "n_arcs", "O_x_std", "O_y_std", "O_x_min", "O_x_max", "O_y_min", "O_y_max"]
            + ["max_abs_O", "res_x_mean", "res_y_mean", "Pass"]
        ].to_string()
    )

    # blocks of the grid (block scope) and blocks inverted (offsets estimated for the images)
    block_offsets = np.load(inversion_paths.get_offset_maps_npz(MAP_POL))["offsets"]  # (N, rows, cols, 2)
    inversion_statistics = summary.copy()
    inversion_statistics["n_blocks"] = block_offsets.shape[1] * block_offsets.shape[2]
    inversion_statistics["n_blocks_inverted"] = int(np.isfinite(block_offsets[..., 0]).any(axis=0).sum())
    inversion_statistics.to_csv(
        inversion_paths.inversion_dir / "inversion_statistics.csv", header=["value"], index_label="statistic"
    )
    print(inversion_statistics[["n_blocks", "n_blocks_inverted"]].to_string())

    show_image(inversion_paths.offset_pairs_plot, (6, 5))
    show_image(inversion_paths.offset_per_image_plot, (13, 4))
    # offset maps (w.r.t. the reference image, per block of 100 pixels) of the first and
    # last images
    for node in (nodes[0], nodes[-1]):
        date = node.start_time.date().isoformat()
        show_image(inversion_paths.offset_maps_dir / f"offset_map_{MAP_POL}_{date}.png", (10, 3.5))

# %% Report: consistency of the two bursts. The bursts are adjacent and acquired together, so
# the misregistration measured by KARIOS on the same pair of dates should be the same
# (offsets in pixels). Mean offsets of each pair, matched on the dates of the pair.
assert len(burst_ids) == 2, "the consistency check compares two bursts"
pairs_per_burst = [
    pd.read_csv(runs[b][1].get_inversion_paths(graph_params_list[0]).stats_per_pair_csv)
    for b in burst_ids
]
both = pairs_per_burst[0].merge(
    pairs_per_burst[1], on=["refdate", "secdate"], suffixes=("_1", "_2")
)
assert len(both) == len(pairs_per_burst[0]) == len(pairs_per_burst[1]), "pairs differ"
consistency = []
for axis in ("x", "y"):
    diff = both[f"mean_{axis}_1"] - both[f"mean_{axis}_2"]
    both[f"diff_{axis}"] = diff
    consistency.append(
        {
            "axis": axis,
            "corr": np.corrcoef(both[f"mean_{axis}_1"], both[f"mean_{axis}_2"])[0, 1],
            # slope of the second burst against the first one (1 if they agree)
            "slope": np.polyfit(both[f"mean_{axis}_1"], both[f"mean_{axis}_2"], 1)[0],
            "diff mean": diff.mean(),
            "diff std": diff.std(),
            "diff max abs": diff.abs().max(),
        }
    )
print(f"Offsets of the pairs: {burst_ids[0]} (1) vs {burst_ids[1]} (2), pixels")
print(
    both[
        ["refdate", "secdate", "mean_x_1", "mean_x_2", "diff_x", "mean_y_1", "mean_y_2", "diff_y"]
    ].round(4).to_string(index=False)
)
print(pd.DataFrame(consistency).set_index("axis").round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, axis in zip(axes, ("x", "y")):
    ax.scatter(both[f"mean_{axis}_1"], both[f"mean_{axis}_2"])
    lim = [both[[f"mean_{axis}_1", f"mean_{axis}_2"]].min().min(), both[[f"mean_{axis}_1", f"mean_{axis}_2"]].max().max()]
    ax.plot(lim, lim, "k--", linewidth=0.8)
    ax.set_xlabel(f"{burst_ids[0]} mean offset {axis} (px)")
    ax.set_ylabel(f"{burst_ids[1]} mean offset {axis} (px)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
fig.tight_layout()
# saved next to the outputs of the bursts and of the phase discontinuities (output/<burst_id>, output/phase_discontinuities)
consistency_dir = Path(base_path) / "output" / "burst_consistency"
consistency_dir.mkdir(parents=True, exist_ok=True)
both.to_csv(consistency_dir / "pair_offsets_two_bursts.csv", index=False)
pd.DataFrame(consistency).to_csv(consistency_dir / "consistency_statistics.csv", index=False)
fig.savefig(consistency_dir / "consistency_bursts.png", dpi=160)
plt.show()

# %% Pass/fail: all the outputs of all the inversions are written, then a failure is reported as a
# warning (not an error), so that a failing pair can be analyzed
failures = [
    m for _, _, inversions in runs.values() for m in (run.failure_message() for run in inversions) if m
]
if failures:
    warnings.warn("Pass/fail test failed:\n" + "\n".join(failures), stacklevel=1)
