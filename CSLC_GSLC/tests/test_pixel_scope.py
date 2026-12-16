"""Tests of the pixel scope: gathering of the offset fields and inversion."""

import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from coregistration.analysis import invert_graph
from coregistration.graph import Edge, Graph, Node, build_redundant_edges
from coregistration.grid import Grid, stack_pixel_offsets
from coregistration.inversion import L1LinprogEstimator, L2Estimator, connected_columns
from coregistration.params import (
    InversionPaths,
    OutputPaths,
    RedundantGraphParams,
    opera_cslc_product_path,
)


def test_stack_pixel_offsets():
    points = [
        pd.DataFrame({"x0": [5.0, 7.0], "y0": [2.0, 3.0], "dx": [1.0, 2.0], "dy": [0.0, 1.0]}),
        pd.DataFrame({"x0": [7.0, 9.0], "y0": [3.0, 1.0], "dx": [10.0, 20.0], "dy": [30.0, 40.0]}),
    ]
    positions, t = stack_pixel_offsets(points, shape=(10, 20))

    assert positions.shape == (3, 2) and t.shape == (2, 3, 2)
    order = {tuple(pos): k for k, pos in enumerate(positions)}
    assert set(order) == {(5, 2), (7, 3), (9, 1)}  # (x = column, y = row)
    np.testing.assert_allclose(t[0, order[(7, 3)]], [2.0, 1.0])
    np.testing.assert_allclose(t[1, order[(7, 3)]], [10.0, 30.0])
    np.testing.assert_allclose(t[0, order[(5, 2)]], [1.0, 0.0])
    assert np.isnan(t[1, order[(5, 2)]]).all()  # no point of arc 1 there
    assert np.isnan(t[0, order[(9, 1)]]).all()


def test_connected_columns():
    edges = [Edge(0, 1), Edge(0, 2), Edge(1, 2), Edge(1, 3), Edge(2, 3)]
    # arcs: (0,1), (0,2), (1,2), (1,3), (2,3); one list of available arcs per column
    columns = [
        [1, 1, 1, 1, 1],  # all arcs
        [1, 1, 0, 1, 0],  # spanning tree
        [1, 0, 1, 0, 0],  # image 3 not reached
        [0, 0, 0, 0, 0],  # no arc
        [1, 1, 0, 0, 0],  # only the arcs from image 0: image 3 not reached
        [1, 0, 0, 1, 1],  # arcs 0->1, 1->3, 2->3: image 2 is reached against the arc orientation
    ]
    valid = np.array(columns, dtype=bool).T
    np.testing.assert_array_equal(
        connected_columns(4, edges, valid), [True, True, False, False, False, True]
    )


def make_synthetic_graph(tmp_path: Path, n_nodes=4, K=2):
    nodes = [
        Node(
            f"prod{i}",
            datetime(2020, 1, 1) + timedelta(days=12 * i),
            93,
            opera_cslc_product_path(f"prod{i}_VV_v1", tmp_path / f"{i}.h5", "VV"),
        )
        for i in range(n_nodes)
    ]
    return Graph(nodes, build_redundant_edges(n_nodes, K))


def write_points(graph, output_paths, o_true, n_points, pair_noise, rng, shape):
    """
    KARIOS-like matching points: each pair has points at the locations of its
    reference image (the points of pairs with the same reference are the same), with
    offsets o_j - o_i + noise. Returns the aggregated pair statistics.
    """
    locations = {}
    rows = []
    for edge in graph.edges:
        node1, node2 = graph.nodes[edge.i], graph.nodes[edge.j]
        if edge.i not in locations:
            locations[edge.i] = np.column_stack(
                [rng.integers(0, shape[1], n_points), rng.integers(0, shape[0], n_points)]
            )
        xy = locations[edge.i]
        d = (o_true[edge.j] - o_true[edge.i]) + rng.normal(0, pair_noise, (n_points, 2))
        pol = node1.product_path.polarization
        pd.DataFrame(
            {
                "x0": xy[:, 0].astype(float),
                "y0": xy[:, 1].astype(float),
                "dx": d[:, 0],
                "dy": d[:, 1],
                "score": 1.0,
            }
        ).to_csv(output_paths.get_karios_points_csv(node1, node2, pol), sep=";", index=False)
        rows.append(
            {
                "i": edge.i,
                "j": edge.j,
                "n_points": n_points,
                "mean_x": d[:, 0].mean(),
                "std_x": d[:, 0].std(),
                "mean_y": d[:, 1].mean(),
                "std_y": d[:, 1].std(),
                "refdate": pd.Timestamp(node1.start_time.date()),
                "secdate": pd.Timestamp(node2.start_time.date()),
                "pol": pol,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic(tmp_path):
    rng = np.random.default_rng(0)
    shape = (60, 80)  # few pixels, so that the pairs share locations by chance
    graph = make_synthetic_graph(tmp_path)
    output_paths = OutputPaths(tmp_path / "out")
    o_true = np.zeros((4, 2))
    o_true[1:] = rng.normal(0, 0.05, (3, 2))
    agg_df = write_points(graph, output_paths, o_true, 2500, 0.0, rng, shape)
    grid = Grid(None, shape, None, None)
    return graph, agg_df, grid, output_paths, o_true


@pytest.mark.parametrize("estimator", [L2Estimator(), L1LinprogEstimator()])
def test_pixel_scope_recovers_the_offsets(synthetic, estimator, tmp_path):
    graph, agg_df, grid, output_paths, o_true = synthetic
    inversion_paths = InversionPaths(tmp_path / "inversion")
    # no noise: the std of the pairs is 0, so uniform weights
    params = RedundantGraphParams(
        K=2, estimator=estimator, weighting="Uniform", inversion_scope="pixel"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = invert_graph(
            graph, agg_df, params, grid, output_paths, 0.8, inversion_paths=inversion_paths
        )

    assert result.o_pixels.shape[0] == 4 and result.o_pixels.shape[2] == 2
    assert result.pixel_positions.shape[0] == result.o_pixels.shape[1] > 0
    np.testing.assert_allclose(
        result.offsets_df[["o_x", "o_y"]].to_numpy(), o_true, atol=1e-9
    )
    # no noise: every inverted pixel gives the true offsets
    np.testing.assert_allclose(
        result.o_pixels, np.broadcast_to(o_true[:, None, :], result.o_pixels.shape), atol=1e-9
    )
    assert inversion_paths.get_offset_pixels_npz("VV").exists()


def test_pixel_scope_inverse_variance_weights_with_noise(synthetic, tmp_path):
    graph, _, grid, output_paths, o_true = synthetic
    rng = np.random.default_rng(3)
    agg_df = write_points(graph, output_paths, o_true, 2500, 0.01, rng, grid.shape)
    params = RedundantGraphParams(K=2, weighting="Inverse_Variance", inversion_scope="pixel")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = invert_graph(graph, agg_df, params, grid, output_paths, 0.8)

    # averaged over the connected pixels, the noise is small
    np.testing.assert_allclose(
        result.offsets_df[["o_x", "o_y"]].to_numpy(), o_true, atol=5e-3
    )
    assert np.isfinite(result.residuals_df[["res_x", "res_y"]].to_numpy()).all()


def test_pixel_scope_warns_when_few_pixels_are_connected(synthetic):
    graph, agg_df, grid, output_paths, _ = synthetic
    params = RedundantGraphParams(K=2, weighting="Uniform", inversion_scope="pixel")
    # the points are spread over many pixels, so few of them are shared
    big_grid = Grid(None, (4000, 6000), None, None)
    rng = np.random.default_rng(1)
    o_true = np.zeros((4, 2))
    agg_df = write_points(graph, output_paths, o_true, 2500, 0.0, rng, big_grid.shape)

    with pytest.warns(RuntimeWarning, match="block scope is better suited"):
        try:
            invert_graph(graph, agg_df, params, big_grid, output_paths, 0.8)
        except RuntimeError:  # possibly no connected pixel at all
            pass


def test_pixel_scope_raises_when_no_pixel_is_connected(synthetic):
    graph, _, _, output_paths, _ = synthetic
    big_shape = (100000, 100000)
    rng = np.random.default_rng(2)
    agg_df = write_points(graph, output_paths, np.zeros((4, 2)), 50, 0.0, rng, big_shape)
    params = RedundantGraphParams(K=2, weighting="Uniform", inversion_scope="pixel")

    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError, match="No pixel"):
        invert_graph(
            graph, agg_df, params, Grid(None, big_shape, None, None), output_paths, 0.8
        )


def test_block_scope_leaves_out_the_points_below_the_confidence_threshold(synthetic):
    graph, agg_df, grid, output_paths, o_true = synthetic
    # add wrong points with a low score to the points of each pair
    rng = np.random.default_rng(5)
    for edge in graph.edges:
        node1, node2 = graph.nodes[edge.i], graph.nodes[edge.j]
        path = output_paths.get_karios_points_csv(node1, node2, "VV")
        df = pd.read_csv(path, sep=";")
        n = 500
        bad = pd.DataFrame(
            {
                "x0": rng.integers(0, grid.shape[1], n).astype(float),
                "y0": rng.integers(0, grid.shape[0], n).astype(float),
                "dx": 5.0,
                "dy": -5.0,
                "score": 0.1,
            }
        )
        pd.concat([df, bad]).to_csv(path, sep=";", index=False)
    params = RedundantGraphParams(
        K=2, weighting="Uniform", inversion_scope="block", block_size=20
    )

    result = invert_graph(graph, agg_df, params, grid, output_paths, 0.8)

    np.testing.assert_allclose(
        result.offsets_df[["o_x", "o_y"]].to_numpy(), o_true, atol=1e-9
    )


def test_block_scope_saves_the_centroids_and_the_residuals_per_pair(synthetic, tmp_path):
    graph, agg_df, grid, output_paths, _ = synthetic
    params = RedundantGraphParams(
        K=2, weighting="Uniform", inversion_scope="block", block_size=20
    )

    inversion_paths = InversionPaths(tmp_path / "inversion")

    result = invert_graph(
        graph, agg_df, params, grid, output_paths, 0.8, inversion_paths=inversion_paths
    )

    maps = np.load(inversion_paths.get_offset_maps_npz("VV"))
    assert maps["centroids"].shape == (result.block_binning.n_blocks, 2)
    # grid (60, 80) in blocks of 20: the first block is centered on (x=10, y=10)
    np.testing.assert_allclose(maps["centroids"][0], [10.0, 10.0])
    assert maps["offsets"].shape[:3] == (4, 3, 4)  # (N, block rows, block cols)

    res = result.residuals_df
    assert list(res.columns) == ["i", "j", "refdate", "secdate", "pol", "res_x", "res_y"]
    assert len(res) == len(graph.edges)
    # noise-free pairs: the arcs are consistent
    np.testing.assert_allclose(res[["res_x", "res_y"]].to_numpy(), 0.0, atol=1e-9)
