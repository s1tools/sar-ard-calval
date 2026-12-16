"""Run KARIOS on each pair of the graph and aggregate its results."""

from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from karios.accuracy_analysis.accuracy_statistics import GeometricStat
from karios.api import KariosAPI, RuntimeConfiguration
from karios.report.circular_error_plot import CircularErrorPlot
from tqdm import tqdm

from coregistration.completion import (
    StaleOutputsError,
    atomic_write,
    fingerprint,
    is_done,
    mark_done,
    read_marker,
)
from coregistration.graph import Graph, Node
from coregistration.params import IntermediatePaths, KariosParams, OutputPaths, PassFailParams

class CircularErrorPlotNoPixelSize(CircularErrorPlot):
    """
    CircularErrorPlot without the "Pixel size : ... EPSG: ..." line of the text box.
    That line is misleading for non-square pixels (it shows 1 m, see redo_ce_plot).
    """

    def _text_box(self, axes):
        n_texts = len(axes.texts)
        super()._text_box(axes)
        for text in axes.texts[n_texts:]:
            lines = text.get_text().split("\n")
            text.set_text("\n".join(l for l in lines if not l.startswith("Pixel size")))


def correct_ce_outputs(edge_dir: Path, stats, x_res: float, y_res: float) -> None:
    """
    Replace the CE90 and CE95 of the KARIOS outputs of the pair (summary.json and the
    table of report.html) by the values of stats, which were computed with the x and y
    pixel sizes (stats holds offsets in meters). KARIOS computes them with the x pixel
    size for both axes, which is biased for non-square pixels. The pixel sizes used are
    recorded in summary.json. Warns if the CE90/CE95 cells of report.html are not found
    (other format of the KARIOS report).
    """
    ce = {name: float(stats.compute_percentile(p, 1.0)) for name, p in (("ce90", 0.9), ("ce95", 0.95))}

    summary_path = Path(edge_dir) / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for name, value in ce.items():
        summary["statistics"][name] = value if math.isfinite(value) else None
    summary["ce_pixel_size"] = {
        "x_res": x_res,
        "y_res": y_res,
        "note": "ce90 and ce95 in meters, with the pixel size of each axis "
        "(KARIOS uses the x pixel size for both)",
    }
    with atomic_write(summary_path) as tmp:
        tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_path = Path(edge_dir) / "report.html"
    html = report_path.read_text(encoding="utf-8")
    for name, value in ce.items():
        label = name.upper()
        html, n_found = re.subn(
            rf"(<tr><th>{label}</th><td>)[^<]*(</td></tr>)",
            lambda m: f"{m.group(1)}{value:.3f}{m.group(2)}",
            html,
        )
        if n_found != 1:
            warnings.warn(
                f"{label} not found in {report_path} ({n_found} matches): the KARIOS "
                "report keeps its values, computed with the x pixel size only",
                RuntimeWarning,
            )
    with atomic_write(report_path) as tmp:
        tmp.write_text(html, encoding="utf-8")


def redo_ce_outputs(api, match_result, accuracy, edge_dir):
    """
    Redo the KARIOS circular error plot (04_ce.png) and the CE90/CE95 of summary.json
    and report.html with non-square pixels (see redo_ce_plot and correct_ce_outputs).
    """
    mon = match_result.monitored_image
    stats = redo_ce_plot(api, match_result, accuracy, Path(edge_dir) / "04_ce.png")
    correct_ce_outputs(edge_dir, stats, abs(mon.x_res), abs(mon.y_res))


def redo_ce_plot(api, match_result, accuracy, out_png):
    """
    Redo the KARIOS circular error plot with non-square pixels.
    KARIOS only warns when |x_res| != |y_res| and uses x_res for both axes when
    converting the offsets to meters (here 5 m x 10 m pixels), so the CE plot
    and CE90/CE95 are biased. Here, dx is scaled with |x_res| and dy with |y_res|
    before computing the statistics and plotting.
    The points are in the row-down convention (y towards the rows). GeometricStat
    reverses y (north-up) since the image has an SRS, so the CE plot and CE90/CE95 are
    north-up, in meters.
    Note: uses private attributes of the KARIOS API. The "Pixel size" line of the text
    box (which would show 1.0 m) is removed.
    """
    mon = match_result.monitored_image
    points = match_result.points.copy()
    points["dx"] *= abs(mon.x_res)  # pixels -> meters, X
    points["dy"] *= abs(mon.y_res)  # pixels -> meters, Y
    pc = api._processing_configuration
    stats = GeometricStat(
        pc.accuracy_analysis_configuration, points, mon.have_pixel_resolution()
    )
    stats.compute_stats(accuracy.statistics.total_pixel)
    CircularErrorPlotNoPixelSize(
        pc.ce_plot_configuration,
        mon,
        match_result.reference_image,
        stats,
        1.0,
        api._runtime_configuration.title_prefix,
    ).plot(Path(out_png))
    return stats


def karios_fingerprint(
    karios_params: KariosParams,
    intermediate_paths: IntermediatePaths,
    node1: Node,
    node2: Node,
    pol: str,
) -> str:
    """
    What the matching points of the pair depend on: the KARIOS matching parameters (KLT,
    image downsampling, shift processing, and the runtime options) and the
    preprocessing of the two images and of the mask.
    The plot settings and the confidence threshold are not included: they do not change
    the matching points (the confidence threshold is applied when they are read), so a
    change of them does not rerun KARIOS. The KARIOS plots, report and summary.json of
    the pairs then keep the old settings until the pair is rerun (FORCE).
    """
    pc = karios_params.processing_configuration
    return fingerprint(
        pc.klt_configuration,
        pc.image_downsampling_configuration,
        pc.shift_image_processing_configuration,
        karios_params.runtime_kwargs,
        read_marker(intermediate_paths.get_node_done_path(node1, pol)),
        read_marker(intermediate_paths.get_node_done_path(node2, pol)),
        read_marker(intermediate_paths.get_edge_mask_done_path(node1, node2, pol)),
    )


def check_no_downsampling(karios_params: KariosParams) -> None:
    """
    The matching points are used as full-resolution pixel offsets and positions. With a
    KARIOS image downsampling ratio above 1, KARIOS writes them in reduced pixels.
    """
    ratio = karios_params.processing_configuration.image_downsampling_configuration.ratio
    if ratio != 1:
        raise ValueError(
            f"KARIOS image downsampling ratio is {ratio}: the matching points would be "
            "in reduced pixels, but the pipeline expects full-resolution pixels (use 1)"
        )


def check_karios_done(
    graph: Graph,
    karios_params: KariosParams,
    intermediate_paths: IntermediatePaths,
    output_paths: OutputPaths,
) -> None:
    """
    Check that KARIOS was run on every pair of the graph with karios_params, on the
    current preprocessed inputs, and that the matching points exist (completion
    markers). Raises StaleOutputsError otherwise: the KLT CSV is written in pieces by
    KARIOS, so a pair whose run did not finish has a partial CSV that must not be read.
    """
    check_no_downsampling(karios_params)
    stale = []
    for edge in graph.edges:
        node1, node2 = graph.nodes[edge.i], graph.nodes[edge.j]
        pol = node1.product_path.polarization
        fp = karios_fingerprint(karios_params, intermediate_paths, node1, node2, pol)
        if not (
            is_done(output_paths.get_karios_done_path(node1, node2, pol), fp)
            and output_paths.get_karios_points_csv(node1, node2, pol).exists()
        ):
            stale.append(f"{node1.short_id}-{node2.short_id}")
    if stale:
        raise StaleOutputsError(
            f"KARIOS results are missing, unfinished or were made with other parameters "
            f"or inputs for {len(stale)} pairs (first: {', '.join(stale[:3])}): run the "
            "KARIOS step (Step.KARIOS)"
        )


def run_karios(
    graph: Graph,
    intermediate_paths: IntermediatePaths,
    output_paths: OutputPaths,
    karios_params: KariosParams,
    force: bool = False,
) -> None:
    """
    Run KARIOS on each edge of the graph (monitored image: node j, reference: node i).
    An edge is skipped if it was already processed with the same KARIOS parameters and
    the same preprocessed images and mask (completion marker, see completion.py),
    unless force. The marker is written once everything is done, including the CE plot.
    An edge whose matching points CSV was deleted is redone. A progress bar shows the
    edges (the skipped ones included).
    """
    check_no_downsampling(karios_params)
    for edge in tqdm(graph.edges, desc="Running KARIOS"):
        node1, node2 = graph.nodes[edge.i], graph.nodes[edge.j]
        pol = node1.product_path.polarization

        marker = output_paths.get_karios_done_path(node1, node2, pol)
        fp = karios_fingerprint(karios_params, intermediate_paths, node1, node2, pol)
        if (
            not force
            and is_done(marker, fp)
            and output_paths.get_karios_points_csv(node1, node2, pol).exists()
        ):
            continue
        marker.unlink(missing_ok=True)  # not done until the end of this run

        runtime_config = RuntimeConfiguration(
            output_directory=output_paths.get_karios_edge_dir(node1, node2, pol),
            **karios_params.runtime_kwargs,
        )

        # Initialize API
        api = KariosAPI(karios_params.processing_configuration, runtime_config)

        # Process images (what to process) and generate plots, without DEM
        match_result, accuracy, reports = api.process(
            monitored_image_path=intermediate_paths.get_backscatter_path(node2, pol),
            reference_image_path=intermediate_paths.get_backscatter_path(node1, pol),
            mask_file_path=intermediate_paths.get_edge_mask_path(node1, node2, pol),
        )

        # redo the CE plot and the CE90/CE95 of the KARIOS outputs, with the correct pixel
        # size in X and Y (overwrites 04_ce.png)
        redo_ce_outputs(
            api,
            match_result,
            accuracy,
            output_paths.get_karios_edge_dir(node1, node2, pol),
        )
        mark_done(marker, fp)  # last: the edge is done


def read_arc_points(
    graph: Graph,
    output_paths: OutputPaths,
    confidence_threshold: float,
    image_zoom: int = 1,
) -> list[pd.DataFrame]:
    """
    The KARIOS matching points of each edge of the graph (KLT_matcher CSV), with
    columns x0, y0 (pixel position in the reference image) and dx, dy (offsets in
    pixels, x towards the columns and y towards the rows, as written by KARIOS), and
    score. Only the points with score above confidence_threshold are kept (as KARIOS
    does for its statistics).
    If KARIOS was run on images zoomed by image_zoom with respect to the grid (see
    preprocessing.image_zoom), x0, y0, dx and dy are divided by image_zoom: they are in
    pixels of the grid.
    """
    points = []
    for edge in tqdm(graph.edges, desc="Reading the matching points"):
        node1, node2 = graph.nodes[edge.i], graph.nodes[edge.j]
        pol = node1.product_path.polarization
        df = pd.read_csv(
            output_paths.get_karios_points_csv(node1, node2, pol),
            sep=";",
            usecols=["x0", "y0", "dx", "dy", "score"],
        )
        df = df[df["score"] > confidence_threshold]
        if image_zoom != 1:
            df = df.assign(**{c: df[c] / image_zoom for c in ["x0", "y0", "dx", "dy"]})
        points.append(df)
    return points


def aggregate_karios_results(
    graph: Graph,
    output_paths: OutputPaths,
    pass_fail_params: PassFailParams,
    karios_params: KariosParams,
    image_zoom: int = 1,
) -> pd.DataFrame:
    """
    Statistics of the offsets of each pair, with the pass/fail test of each pair. One
    row per edge, in the order of graph.edges. The offsets are in pixels of the grid (see
    read_arc_points for image_zoom).
    The statistics are computed from the matching points (KLT_matcher CSV) with the
    score above the confidence threshold of KARIOS, as KARIOS does. Offsets are in
    pixels, with the convention of the points: x towards the columns, y towards the
    rows (down). Note that correl_res.txt of KARIOS is not used: it has the y offsets
    in the north-up convention, and it is appended to at each run.
    """
    p = pass_fail_params
    points = read_arc_points(
        graph, output_paths, karios_params.confidence_threshold, image_zoom
    )

    rows = []
    for edge, df in zip(graph.edges, points):
        node1, node2 = graph.nodes[edge.i], graph.nodes[edge.j]
        pol = node1.product_path.polarization

        dx, dy = df["dx"].to_numpy(), df["dy"].to_numpy()
        # no point: NaN statistics, the pair does not pass
        mean_x, std_x = (dx.mean(), dx.std()) if len(dx) else (np.nan, np.nan)
        mean_y, std_y = (dy.mean(), dy.std()) if len(dy) else (np.nan, np.nan)

        rows.append(
            {
                "i": edge.i,
                "j": edge.j,
                "n_points": len(df),
                "mean_x": mean_x,
                "std_x": std_x,
                "mean_y": mean_y,
                "std_y": std_y,
                "refdate": node1.start_time.date(),
                "secdate": node2.start_time.date(),
                "pol": pol,
                # pass fail test for the individual pair
                "Pass": bool(
                    abs(mean_x) < p.pair_max_offset_mean
                    and abs(mean_y) < p.pair_max_offset_mean
                    and abs(std_x) < p.pair_max_offset_std
                    and abs(std_y) < p.pair_max_offset_std
                ),
            }
        )

    agg_df = pd.DataFrame(rows)  # clean RangeIndex, proper dtypes, no "index" column
    agg_df["refdate"] = pd.to_datetime(agg_df["refdate"])
    agg_df["secdate"] = pd.to_datetime(agg_df["secdate"])
    return agg_df
