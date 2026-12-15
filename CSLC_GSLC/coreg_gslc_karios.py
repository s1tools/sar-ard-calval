#!/usr/bin/env python
# coding: utf-8
"""
Coregistration validation of OPERA GSLC (CSLC-S1) products on a redundant graph
(CSLC/GSLC CalVal plan section 4.1, ATBD section 2.1.2).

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

from coregistration.graph import Graph, build_redundant_edges, compute_consec_temporal_separation, track_to_name
from coregistration.grid import get_common_grid
from coregistration.inversion import L1LinprogEstimator
from coregistration.inversion_run import run_inversion
from coregistration.karios_run import run_karios
from coregistration.params import (
    ImagePreprocessingParams,
    InputParams,
    IntermediatePaths,
    KariosParams,
    OutputPaths,
    PassFailParams,
    RedundantGraphParams,
)
from coregistration.preprocessing import (
    build_edge_masks,
    check_preprocessing_done,
    image_zoom,
    preprocess_nodes,
)
from coregistration.products import build_nodes, download_products, search_products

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
FORCE = True
# Use the azimuth carrier phase and the flattening phase of the products to unflatten and
# deramp the complex backscatter, then zoom, detect, filter and decimate it (see
# ImagePreprocessingParams.zoom and .sigma). False: plain amplitude, intensity or dB of the
# complex backscatter, for the products that do not have these two layers.
USE_PHASE_LAYERS = True

# %% Paths
base_path = Path(
    "~/userfiles/projects/gencp_sar/opera/gencp_opera_coreg_phoenix"
).expanduser()
input_data_path = base_path / "input_data"

# %% Download the OPERA GSLC (CSLC) products of the year 2020
site = "Phoenix"
burst_ids = ["T093_197804_IW3"]

results = search_products(
    burst_ids,
    start="2019-12-31T23:00:00Z",
    end="2020-12-31T22:59:59Z",
    max_results=250,
)
if Step.DOWNLOAD in STEPS:
    download_products(results, input_data_path)

# %% Graph of connected products on which offsets will be analyzed
nodes = build_nodes(results, input_data_path, use_phase_layers=USE_PHASE_LAYERS)

# single track
tracks = {node.track for node in nodes}
assert len(tracks) == 1, f"This script only handles a single track, got {tracks}"
track_name = track_to_name(tracks.pop())
print(track_name, len(nodes))

# the files of the pipeline are named by track and date: one product per date
assert len({node.short_id for node in nodes}) == len(nodes), (
    "Several products have the same track and date"
)

# check that the temporal separation is reasonable.
print(Counter(compute_consec_temporal_separation(nodes)))

# %% Input parameters
input_params = InputParams(
    # decimate=True: the zoomed detected image is filtered (Gaussian, sigma in zoomed pixels)
    # and decimated back to the original grid, so that KARIOS runs on the grid of the products
    # (decimate=False would keep the zoomed images, with the KARIOS pixel parameters in zoomed pixels)
    img_preprocessing_params=ImagePreprocessingParams(
        scale="amplitude", percentile=1, as_uint8=True, zoom=2, sigma=0.75, decimate=True
    ),
    # one inversion (own folder summary/inversion_summary_{hash}) per graph parameters
    graph_params_list=(
        RedundantGraphParams(
            K=3,
            reference_index=0,
            estimator=L1LinprogEstimator(),
            weighting="Inverse_Std",
            inversion_scope="block",
            block_size=100,
        ),
    ),
    pass_fail_params=PassFailParams(),
    karios_params=KariosParams(),
)
graph_params_list = input_params.graph_params_list
# the matching points of KARIOS are divided by this factor to get pixels of the grid
karios_image_zoom = image_zoom(nodes, input_params.img_preprocessing_params)

# Construct the redundant graph of each graph parameters: each product is connected to its K
# next neighbors. Preprocessing and KARIOS run on the pairs of all the graphs (the pairs
# that are already done are skipped).
graphs = []
for graph_params in graph_params_list:
    assert graph_params.reference_index < len(nodes), "reference_index out of range"
    graphs.append(Graph(nodes, build_redundant_edges(len(nodes), graph_params.K)))
    print(f"K={graph_params.K}: {len(graphs[-1].edges)} pairs")

# Verify that all products have the same geometry/Grid
grid = get_common_grid(nodes)

intermediate_paths = IntermediatePaths(base_path / "run-with-antialias" / "intermediate_data" / track_name)
output_paths = OutputPaths(base_path / "run-with-antialias" / "output" / track_name)

# %% Prepare KARIOS input: preprocessed images and masks of the pairs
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

# %% Run KARIOS on each pair
if Step.KARIOS in STEPS:
    for graph in graphs:
        run_karios(
            graph, intermediate_paths, output_paths, input_params.karios_params, force=FORCE
        )

# %% Invert each redundant graph, in its own folder summary/inversion_summary_{hash}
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
                track_name,
                image_zoom=karios_image_zoom,
            )
        )

# %% Report: statistics of the pairs (Table "Statistics of the offsets of the pairs")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd
from IPython import get_ipython

# KARIOS selects the non-interactive Agg backend when it is imported: in a notebook, show
# the figures inline again (nothing to do in a script)
if get_ipython() is not None:
    get_ipython().run_line_magic("matplotlib", "inline")

inversion_paths = output_paths.get_inversion_paths(graph_params_list[0])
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
print("Offsets of the pairs (pixels)")
print(pair_statistics.to_string())

# %% Report: statistics of the inversion (offsets of the images w.r.t. the median image and
# residuals of the arcs, in pixels)
summary = pd.read_csv(inversion_paths.stats_summary_csv).iloc[0]
print("Inversion (pixels)")
print(
    summary[
        ["n_images", "n_arcs", "O_x_std", "O_y_std", "O_x_min", "O_x_max", "O_y_min", "O_y_max"]
        + ["max_abs_O", "res_x_mean", "res_y_mean", "Pass"]
    ].to_string()
)


# %% Report: offsets of the pairs and of the images (figures of the inversion folder)
def show_image(path, figsize):
    fig = plt.figure(figsize=figsize)
    plt.imshow(mpimg.imread(path))
    plt.axis("off")
    fig.tight_layout()
    plt.show()


show_image(inversion_paths.offset_pairs_plot, (6, 5))
show_image(inversion_paths.offset_per_image_plot, (13, 4))

# %% Report: offset maps of two images (offsets w.r.t. the reference image, per block of 100 pixels)
# Polarization and dates of the offset maps to show
MAP_POL = "VV"
MAP_DATES = ["2020-02-13", "2020-07-30"]
for date in MAP_DATES:
    show_image(inversion_paths.offset_maps_dir / f"offset_map_{MAP_POL}_{date}.png", (10, 3.5))

# %% Pass/fail: all the outputs of all the inversions are written before failing, so that a
# failing pair can be analyzed (the redundant graph gives the offsets of the images anyway)
failures = [m for m in (run.failure_message() for run in inversions) if m]
assert not failures, "\n".join(failures)
