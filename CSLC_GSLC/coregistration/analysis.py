"""Inversion of the redundant graph and per-image test of the stack."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm import tqdm

from coregistration.graph import Graph
from coregistration.grid import BlockBinning, Grid, stack_pixel_offsets
from coregistration.inversion import connected_columns, invert_offsets_blocks
from coregistration.karios_run import read_arc_points
from coregistration.params import InversionPaths, OutputPaths, PassFailParams, RedundantGraphParams


MIN_CONNECTED_PIXEL_FRACTION = 0.5
"""
Below this fraction of connected pixels, the pixel scope warns.
"""


def arc_weights(
    weighting: str, n_points: np.ndarray, std_xy: np.ndarray
) -> np.ndarray | None:
    """
    Weights of the arcs, per component (x, y), or None for uniform weights.

    The weights standardize the residuals by the scale of the error of the arc
    estimate, which is the std of a mean of n points: sigma_mean = sigma / sqrt(n).
    The weight depends on the norm of the estimator (ATBD 2.1.2): the inverse variance
    1 / sigma_mean^2 for the L2 norm, and the inverse standard deviation 1 / sigma_mean
    for the L1 norm (the loss is |r| / sigma_mean: dimensionless, as the residuals
    divided by their scale). Choose the weighting accordingly.

    Args:
        weighting: "Uniform", "Inverse_Variance" (w = n / sigma^2, for the L2 norm) or
            "Inverse_Std" (w = sqrt(n) / sigma, for the L1 norm).
        n_points: number of points each arc estimate is the mean of, shape (M,)
            (global scope) or (M, n_blocks) (block scope).
        std_xy: std of the offsets of the matching points of each pair, shape (M, 2).

    Returns:
        None, or the weights of shape n_points.shape + (2,).

    Raises:
        ValueError: with Inverse_Variance or Inverse_Std, if a std is zero or not finite
            (the weight is infinite or undefined, e.g. a pair with a single point or
            without points).
    """
    if weighting == "Uniform":
        return None
    if weighting in ("Inverse_Variance", "Inverse_Std"):
        if not (np.all(np.isfinite(std_xy)) and np.all(std_xy > 0)):
            bad = np.flatnonzero(~np.all(np.isfinite(std_xy) & (std_xy > 0), axis=1))
            raise ValueError(
                f"{weighting} weighting needs a finite, positive std for each pair; "
                f"pairs (rows of agg_df) {bad.tolist()} have a zero or undefined std "
                "(use Uniform weighting, or check the KARIOS results of these pairs)"
            )
        n = n_points[..., None]
        std = std_xy.reshape(std_xy.shape[0], *([1] * (n_points.ndim - 1)), 2)
        if weighting == "Inverse_Variance":
            return n / std**2  # 1 / variance of the mean (sigma^2 / n)
        return np.sqrt(n) / std  # 1 / std of the mean (sigma / sqrt(n))
    raise NotImplementedError(f"weighting={weighting!r} is not implemented")


@dataclass(frozen=True)
class InversionResult:
    offsets_df: pd.DataFrame
    """
    Offsets of each image with respect to the reference image: columns
    date, pol, o_x, o_y (in pixels; x along the columns, y along the rows, pointing
    down, as the KARIOS matching points). In the notation of the ATBD, o_x and o_y are
    the offsets Oi: the offsets oi estimated by the inversion, averaged over the
    inverted blocks or pixels (block and pixel scopes; the global scope gives oi = Oi).
    """
    residuals_df: pd.DataFrame
    """
    Residual of each arc (one row per edge, in the order of graph.edges): columns
    i, j, refdate, secdate, pol, res_x, res_y. res_x and res_y are the magnitude of the
    residual of the arc, in pixels (RMS over the blocks or pixels for the block and
    pixel scopes, absolute value for the global scope).
    """
    block_binning: BlockBinning | None = None
    """
    Only for the block scope.
    """
    o_blocks: np.ndarray | None = None
    """
    Only for the block scope: offsets of each image on each block, shape
    (N, n_blocks, 2), NaN where not estimated.
    """
    pixel_positions: np.ndarray | None = None
    """
    Only for the pixel scope: (x = column, y = row) of the inverted pixels, shape (P, 2).
    """
    o_pixels: np.ndarray | None = None
    """
    Only for the pixel scope: offsets of each image at the inverted pixels, shape
    (N, P, 2).
    """


def rms_over_columns(residuals: np.ndarray) -> np.ndarray:
    """
    Root mean square of the residuals of each arc over the columns (blocks or pixels)
    where it has a residual (not NaN): shape (M, B, 2) -> (M, 2). The residuals of an
    arc have both signs, so their mean would understate the misfit. NaN for an arc
    without any residual.
    """
    count = np.sum(~np.isnan(residuals), axis=1)
    total = np.nansum(residuals**2, axis=1)
    mean_square = np.divide(
        total, count, out=np.full(total.shape, np.nan), where=count > 0
    )
    return np.sqrt(mean_square)


def invert_graph(
    graph: Graph,
    agg_df: pd.DataFrame,
    graph_params: RedundantGraphParams,
    grid: Grid,
    output_paths: OutputPaths,
    confidence_threshold: float,
    inversion_paths: InversionPaths | None = None,
    image_zoom: int = 1,
) -> InversionResult:
    """
    Invert the redundant graph of the pair offsets (ATBD 2.1.2) to get the offsets of
    each image with respect to the reference image. agg_df has one row per edge (see
    aggregate_karios_results) and is not modified.
    For the block and pixel scopes, only the matching points with a KARIOS score above
    confidence_threshold are used (as in the pair statistics of agg_df, which gives the
    weights).
    The matching points are read from output_paths (KARIOS results). If inversion_paths is
    given, the offset maps (block scope) or the offsets of the pixels (pixel scope) are
    saved in it (npz); otherwise nothing is written. image_zoom is the zoom of the images on
    which KARIOS was run (see karios_run.read_arc_points); grid is the grid of the products.
    """
    assert graph_params.reference_index < len(graph.nodes), "reference_index out of range"
    # the weights and estimates are taken from the rows of agg_df: they must be the arcs
    if list(zip(agg_df["i"], agg_df["j"])) != [(e.i, e.j) for e in graph.edges]:
        raise ValueError("The rows of agg_df do not match the edges of the graph")
    estimator = graph_params.estimator
    n_nodes = len(graph.nodes)

    block_binning = None
    o_blocks = None
    pixel_positions = None
    o_pixels = None

    # Arc weights (see arc_weights); sigma is the std of the offsets of the matching
    # points of the pair (from KARIOS, per component).
    pair_std_xy = agg_df[["std_x", "std_y"]].to_numpy()  # (M, 2)

    if graph_params.inversion_scope == "global":
        # t_ij = o_j - o_i + eps_ij: the pair offsets are the means of the KARIOS results
        t_xy = agg_df[["mean_x", "mean_y"]].to_numpy()
        no_estimate = np.flatnonzero(np.isnan(t_xy).any(axis=1))
        if len(no_estimate):
            raise ValueError(
                "The global scope needs an estimate for every pair; no estimate (no "
                f"matching point) for the pairs (rows of agg_df) {no_estimate.tolist()}"
            )
        w_xy = arc_weights(
            graph_params.weighting, agg_df["n_points"].to_numpy(), pair_std_xy
        )
        o_xy, res_xy = estimator.invert_offsets(
            n_nodes, graph.edges, t_xy, graph_params.reference_index, weights=w_xy
        )
        res_xy = np.abs(res_xy)

    elif graph_params.inversion_scope == "block":
        # The offset field of each pair (KARIOS matching points) is averaged on blocks,
        # and the inversion is done independently on each block.
        block_binning = BlockBinning(grid.shape, graph_params.block_size)

        t_blocks = []  # per arc, (n_blocks, 2): mean (dx, dy) in each block
        n_blocks_points = []  # per arc, (n_blocks,): number of points in each block
        for points in read_arc_points(
            graph, output_paths, confidence_threshold, image_zoom
        ):
            block_means, block_counts = block_binning.bin_offsets(points)
            t_blocks.append(block_means)
            n_blocks_points.append(block_counts)
        t_blocks = np.stack(t_blocks)  # (M, n_blocks, 2)
        n_blocks_points = np.stack(n_blocks_points)  # (M, n_blocks)

        # n = n_block, with the std of the pair used for all its blocks (the pair std
        # is more reliable than the std of a few points in a block)
        w_blocks = arc_weights(
            graph_params.weighting, n_blocks_points, pair_std_xy
        )  # (M, n_blocks, 2) or None

        o_list, res_list = [], []
        for k in range(2):  # x and y components are independent
            o_k, res_k = invert_offsets_blocks(
                n_nodes,
                graph.edges,
                t_blocks[:, :, k],
                graph_params.reference_index,
                weights=None if w_blocks is None else w_blocks[:, :, k],
                estimator=estimator,
            )
            o_list.append(o_k)
            res_list.append(res_k)
        o_blocks = np.stack(o_list, axis=-1)  # (N, n_blocks, 2)
        res_blocks = np.stack(res_list, axis=-1)  # (M, n_blocks, 2)

        n_valid = int((~np.isnan(o_blocks[0, :, 0])).sum())
        print(f"{n_valid} / {block_binning.n_blocks} blocks inverted")
        assert n_valid > 0, "no block could be inverted"

        # offset maps (one per image), saved for later analysis
        if inversion_paths is not None:
            np.savez_compressed(
                inversion_paths.get_offset_maps_npz(graph.nodes[0].product_path.polarization),
                offsets=block_binning.to_maps(o_blocks),
                centroids=block_binning.centroids,  # (n_blocks, 2): x = column, y = row
                block_size=block_binning.block_size,
                dates=[n.start_time.date().isoformat() for n in graph.nodes],
            )

        # spatial average over the inverted blocks: Oi = mean(oi)
        o_xy = np.nanmean(o_blocks, axis=1)  # (N, 2)
        res_xy = rms_over_columns(res_blocks)  # (M, 2)

    elif graph_params.inversion_scope == "pixel":
        # The inversion is done independently on each pixel where the arcs available
        # (pairs with a matching point there) connect all the images.
        positions, t_pixels = stack_pixel_offsets(
            read_arc_points(graph, output_paths, confidence_threshold, image_zoom),
            grid.shape,
        )
        has_point = ~np.isnan(t_pixels[:, :, 0])  # (M, P)
        keep = connected_columns(n_nodes, graph.edges, has_point)
        print(
            f"{int(keep.sum())} / {len(positions)} pixels with a matching point have "
            "a connected graph"
        )
        if keep.mean() < MIN_CONNECTED_PIXEL_FRACTION:
            warnings.warn(
                f"Only {keep.mean():.1%} of the pixels with a matching point have a "
                "connected graph (the pixel scope needs the pairs to be matched at the "
                "same locations). KARIOS detects its key points independently in the "
                "reference image of each pair, so only pairs with the same reference "
                "image share their locations: the block scope is better suited to "
                "KARIOS, the pixel scope to dense matchers on a fixed grid (autoRIFT).",
                RuntimeWarning,
                stacklevel=2,
            )
        if not keep.any():
            raise RuntimeError(
                "No pixel has all the images connected by the matching points of the "
                "pairs: the pixel scope needs pairs matched at the same locations"
            )
        positions, t_pixels, has_point = positions[keep], t_pixels[:, keep], has_point[:, keep]

        # one point per pixel (n = 1), with the std of the pair
        w_pixels = arc_weights(
            graph_params.weighting, has_point.astype(float), pair_std_xy
        )  # (M, P, 2) or None

        o_list, res_list = [], []
        for k in range(2):  # x and y components are independent
            o_k, res_k = invert_offsets_blocks(
                n_nodes,
                graph.edges,
                t_pixels[:, :, k],
                graph_params.reference_index,
                weights=None if w_pixels is None else w_pixels[:, :, k],
                estimator=estimator,
            )
            o_list.append(o_k)
            res_list.append(res_k)
        o_pixels = np.stack(o_list, axis=-1)  # (N, P, 2)
        res_pixels = np.stack(res_list, axis=-1)  # (M, P, 2)
        pixel_positions = positions

        if inversion_paths is not None:
            np.savez_compressed(
                inversion_paths.get_offset_pixels_npz(graph.nodes[0].product_path.polarization),
                positions=positions,
                offsets=o_pixels,
                dates=[n.start_time.date().isoformat() for n in graph.nodes],
            )

        # spatial average over the inverted pixels: Oi = mean(oi)
        o_xy = np.nanmean(o_pixels, axis=1)  # (N, 2)
        res_xy = rms_over_columns(res_pixels)  # (M, 2)

    else:
        raise NotImplementedError(
            f"inversion_scope={graph_params.inversion_scope!r} is not implemented"
        )

    # arc residuals (magnitude: see InversionResult.residuals_df)
    residuals_df = agg_df[["i", "j", "refdate", "secdate", "pol"]].copy()
    residuals_df["res_x"], residuals_df["res_y"] = res_xy[:, 0], res_xy[:, 1]

    # offsets of each image with respect to the reference image
    offsets_df = pd.DataFrame(
        {
            "date": pd.to_datetime([n.start_time.date() for n in graph.nodes]),
            "pol": [n.product_path.polarization for n in graph.nodes],
            "o_x": o_xy[:, 0],
            "o_y": o_xy[:, 1],
        }
    )
    return InversionResult(
        offsets_df, residuals_df, block_binning, o_blocks, pixel_positions, o_pixels
    )


def add_per_image_test(
    offsets_df: pd.DataFrame, pass_fail_params: PassFailParams
) -> pd.DataFrame:
    """
    Add to offsets_df the offsets with respect to the median image offset, columns
    O_x, O_y (the offsets Ôi of the ATBD, Ôi = Oi - temporal_median(Oi)), and the
    per-image test |Ôi| < Omax in x and y (column Pass). Returns a copy.

    offsets_df holds the offsets Oi (columns o_x, o_y), which are already averaged over
    the blocks or pixels (block and pixel scopes), so the median over the images is
    taken after the spatial average, as in the ATBD (Table 2.2).
    """
    p = pass_fail_params
    offsets_df = offsets_df.copy()

    # Ôi = Oi - temporal_median(Oi): offsets with respect to the median image offset
    # (independent of the chosen reference image, which only adds a constant to all the
    # offsets)
    offsets_df["O_x"] = offsets_df["o_x"] - offsets_df["o_x"].median()
    offsets_df["O_y"] = offsets_df["o_y"] - offsets_df["o_y"].median()
    offsets_df["Pass"] = (offsets_df["O_x"].abs() < p.Omax) & (
        offsets_df["O_y"].abs() < p.Omax
    )
    return offsets_df


def describe(s: pd.Series) -> dict:
    """mean, std, min, max and percentiles"""
    return {
        "mean": s.mean(),
        "std": s.std(),
        "min": s.min(),
        "max": s.max(),
        "p5": s.quantile(0.05),
        "p50": s.quantile(0.5),
        "p95": s.quantile(0.95),
    }


def summarize_stack(
    offsets_df: pd.DataFrame, residuals_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Stack-level summary, one row per polarization: statistics of the image offsets
    (Ôi, columns O_x, O_y) and of the arc residuals (res_x, res_y), and the stack test (all the
    images pass).
    """
    rows = []
    for pol, pol_offsets in offsets_df.groupby("pol"):
        pol_pairs = residuals_df[residuals_df["pol"] == pol]
        row = {"pol": pol, "n_images": len(pol_offsets), "n_arcs": len(pol_pairs)}
        for name, values in {
            "O_x": pol_offsets["O_x"],
            "O_y": pol_offsets["O_y"],
            "res_x": pol_pairs["res_x"],
            "res_y": pol_pairs["res_y"],
        }.items():
            row.update({f"{name}_{k}": v for k, v in describe(values).items()})
        row["max_abs_O"] = max(
            pol_offsets["O_x"].abs().max(), pol_offsets["O_y"].abs().max()
        )
        # the stack passes if all images pass
        row["Pass"] = bool(pol_offsets["Pass"].all())
        rows.append(row)

    return pd.DataFrame(rows)
