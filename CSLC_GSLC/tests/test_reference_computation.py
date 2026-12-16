"""
Tests of the inversion of the graph (global, block and pixel scopes) against an
independent computation written with plain numpy/pandas, on noisy data whose offsets
vary in space, with different noise in x and y and different numbers of points per pair
(so that weights, residuals and averages over the blocks are all exercised).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from coregistration.analysis import invert_graph
from coregistration.grid import Grid
from coregistration.inversion import L2Estimator
from coregistration.karios_run import aggregate_karios_results
from coregistration.params import KariosParams, OutputPaths, PassFailParams, RedundantGraphParams
from tests.test_pixel_scope import make_synthetic_graph

N_NODES = 4
THRESHOLD = 0.8


def write_noisy_points(graph, output_paths, rng, shape, n_points, drop=None):
    """
    Points of each pair at unique random pixels, with the offsets
    o_j(x, y) - o_i(x, y) + noise, where the offset of each image varies linearly in
    space, and the noise differs between pairs and between x and y.

    n_points: number of points of each pair. drop: function (x, y) -> bool array of the
    points to remove from the pair (index of the pair given as first argument).
    """
    n_rows, n_cols = shape
    base = rng.normal(0, 0.05, (len(graph.nodes), 2))
    gradient = rng.normal(0, 0.05, (len(graph.nodes), 2, 2))  # (image, component, x/y)
    sigma = rng.uniform(0.005, 0.03, (len(graph.edges), 2))

    def field(k, x, y):  # offset of image k at the points: (n, 2)
        return base[k] + gradient[k, :, 0] * (x / n_cols)[:, None] + gradient[k, :, 1] * (y / n_rows)[:, None]

    for m, edge in enumerate(graph.edges):
        node1, node2 = graph.nodes[edge.i], graph.nodes[edge.j]
        flat = rng.choice(n_rows * n_cols, size=n_points[m], replace=False)
        y, x = np.divmod(flat, n_cols)
        if drop is not None:
            keep = ~drop(m, x, y)
            x, y = x[keep], y[keep]
        d = field(edge.j, x, y) - field(edge.i, x, y) + rng.normal(0, 1, (len(x), 2)) * sigma[m]
        pd.DataFrame(
            {"x0": x.astype(float), "y0": y.astype(float), "dx": d[:, 0], "dy": d[:, 1], "score": 1.0}
        ).to_csv(output_paths.get_karios_points_csv(node1, node2, "VV"), sep=";", index=False)


def fit(edges, t, w, n_nodes):
    """
    Weighted least squares with the reference image 0, from the arcs available (t, w of
    shape (m,)): offsets (N,) and residuals (m,), None if the arcs do not connect the
    images.
    """
    A_full = np.zeros((len(edges), n_nodes))
    for k, (i, j) in enumerate(edges):
        A_full[k, j], A_full[k, i] = 1.0, -1.0
    A = A_full[:, 1:]
    if np.linalg.matrix_rank(A) < n_nodes - 1:
        return None
    sqrt_w = np.sqrt(w)
    solution = np.linalg.lstsq(sqrt_w[:, None] * A, sqrt_w * t, rcond=None)[0]
    o = np.r_[0.0, solution]
    return o, t - A_full @ o


def reference_weights(weighting, n, std):
    """Weights of the arcs from the number of points n and the std of the pair."""
    if weighting == "Inverse_Variance":
        return n / std**2
    if weighting == "Inverse_Std":
        return np.sqrt(n) / std
    return np.ones(len(n))


def reference(graph, output_paths, agg_df, shape, scope, block_size, weighting):
    """
    Offsets of the images (N, 2) and residual magnitudes of the arcs (M, 2).
    """
    n_arcs = len(graph.edges)
    arcs = [(e.i, e.j) for e in graph.edges]
    std = agg_df[["std_x", "std_y"]].to_numpy()

    if scope == "global":
        o = np.zeros((N_NODES, 2))
        res = np.zeros((n_arcs, 2))
        for c, mean_col in enumerate(("mean_x", "mean_y")):
            w = reference_weights(weighting, agg_df["n_points"].to_numpy(), std[:, c])
            o[:, c], r = fit(arcs, agg_df[mean_col].to_numpy(), w, N_NODES)
            res[:, c] = np.abs(r)
        return o, res

    n_cols = int(np.ceil(shape[1] / block_size))
    per_arc = []  # per arc: DataFrame indexed by block with dx_mean, dy_mean, count
    for edge in graph.edges:
        node1, node2 = graph.nodes[edge.i], graph.nodes[edge.j]
        df = pd.read_csv(output_paths.get_karios_points_csv(node1, node2, "VV"), sep=";")
        df = df[df["score"] > THRESHOLD]
        df["block"] = (df["y0"] // block_size) * n_cols + df["x0"] // block_size
        g = df.groupby("block")
        per_arc.append(pd.DataFrame({"dx": g["dx"].mean(), "dy": g["dy"].mean(), "n": g.size()}))

    blocks = sorted(set().union(*[set(a.index) for a in per_arc]))
    o_sum = np.zeros((N_NODES, 2))
    n_inverted = np.zeros(2)
    res_sq = np.zeros((n_arcs, 2))
    res_n = np.zeros((n_arcs, 2))
    for b in blocks:
        available = [m for m in range(n_arcs) if b in per_arc[m].index]
        for c, col in enumerate(("dx", "dy")):
            t = np.array([per_arc[m].loc[b, col] for m in available])
            n = np.array([per_arc[m].loc[b, "n"] for m in available], dtype=float)
            w = reference_weights(weighting, n, std[available, c])
            solved = fit([arcs[m] for m in available], t, w, N_NODES)
            if solved is None:
                continue
            o_sum[:, c] += solved[0]
            n_inverted[c] += 1
            res_sq[available, c] += solved[1] ** 2
            res_n[available, c] += 1
    o = o_sum / n_inverted
    with np.errstate(invalid="ignore", divide="ignore"):
        res = np.sqrt(res_sq / res_n)
    return o, res


CASES = [
    ("global", None, (60, 80)),
    ("block", 20, (60, 80)),
    ("pixel", 1, (6, 8)),
]


@pytest.mark.parametrize("weighting", ["Inverse_Variance", "Inverse_Std", "Uniform"])
@pytest.mark.parametrize("scope, block_size, shape", CASES)
def test_inversion_matches_an_independent_computation(
    tmp_path, scope, block_size, shape, weighting
):
    rng = np.random.default_rng(7)
    graph = make_synthetic_graph(tmp_path, n_nodes=N_NODES, K=2)  # arcs 01 02 12 13 23
    output_paths = OutputPaths(tmp_path / "out")
    n_pixels = shape[0] * shape[1]
    # different number of points per pair; no point of the arc 1-3 in the left part of
    # the image, so that some blocks (or pixels) have fewer arcs
    n_points = [int(n_pixels * f) for f in (0.12, 0.2, 0.15, 0.1, 0.18)]
    if scope == "pixel":
        n_points = [int(n_pixels * f) for f in (0.9, 1.0, 0.8, 0.85, 0.95)]
    write_noisy_points(
        graph, output_paths, rng, shape, n_points,
        drop=lambda m, x, y: (m == 3) & (x < shape[1] // 4),
    )
    agg_df = aggregate_karios_results(graph, output_paths, PassFailParams(), KariosParams())
    assert agg_df["std_x"].nunique() == len(agg_df)  # different std in each pair
    assert not np.allclose(agg_df["std_x"], agg_df["std_y"])
    params = RedundantGraphParams(
        K=2,
        estimator=L2Estimator(),
        weighting=weighting,
        inversion_scope=scope,
        block_size=block_size or 1,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = invert_graph(graph, agg_df, params, Grid(None, shape, None, None), output_paths, THRESHOLD)

    o_ref, res_ref = reference(
        graph, output_paths, agg_df, shape, scope, block_size or 1, weighting
    )
    np.testing.assert_allclose(
        result.offsets_df[["o_x", "o_y"]].to_numpy(), o_ref, atol=1e-10
    )
    np.testing.assert_allclose(
        result.residuals_df[["res_x", "res_y"]].to_numpy(), res_ref, atol=1e-10
    )
    # the residuals are not zero: the test would not see the residual statistic
    assert (res_ref > 1e-4).all()
