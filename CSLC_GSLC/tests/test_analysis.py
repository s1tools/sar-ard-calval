"""Tests of the weights, of the inversion of the graph (global and block scopes) and of
the per-image test and stack summary."""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from coregistration.analysis import add_per_image_test, arc_weights, invert_graph, summarize_stack
from coregistration.graph import Graph, Node, build_redundant_edges
from coregistration.inversion import L1IRLSEstimator, L1LinprogEstimator, L2Estimator
from coregistration.params import PassFailParams, RedundantGraphParams, opera_cslc_product_path
from tests.test_pixel_scope import synthetic  # noqa: F401 (fixture)


def _nodes(n):
    return [
        Node(
            f"prod{i}",
            datetime(2020, 1, 1) + timedelta(days=12 * i),
            93,
            opera_cslc_product_path(f"prod{i}_VV_v1", Path(f"{i}.h5"), "VV"),
        )
        for i in range(n)
    ]


def _graph(n, edges):
    return Graph(_nodes(n), edges)


# --- arc_weights ------------------------------------------------------------------


def test_arc_weights_shapes_global_and_block():
    std = np.array([[0.1, 0.2], [0.2, 0.4], [0.1, 0.1]])  # (M, 2)

    w_global = arc_weights("Inverse_Variance", np.array([100.0, 50.0, 10.0]), std)
    assert w_global.shape == (3, 2)
    np.testing.assert_allclose(w_global[1], [50 / 0.04, 50 / 0.16])

    n_blocks = np.array([[4.0, 8.0], [1.0, 2.0], [3.0, 3.0]])  # (M, B)
    w_block = arc_weights("Inverse_Variance", n_blocks, std)
    assert w_block.shape == (3, 2, 2)
    # arc 1, block 1: n = 2, sigma = (0.2, 0.4)
    np.testing.assert_allclose(w_block[1, 1], [2 / 0.04, 2 / 0.16])
    # the std of an arc is the same in all its blocks
    np.testing.assert_allclose(w_block[0, 0] / w_block[0, 1], [0.5, 0.5])


def test_arc_weights_inverse_std_shapes_global_and_block():
    std = np.array([[0.1, 0.2], [0.2, 0.4], [0.1, 0.1]])  # (M, 2)

    w_global = arc_weights("Inverse_Std", np.array([100.0, 50.0, 10.0]), std)
    assert w_global.shape == (3, 2)
    np.testing.assert_allclose(w_global[1], [np.sqrt(50) / 0.2, np.sqrt(50) / 0.4])

    n_blocks = np.array([[4.0, 8.0], [1.0, 2.0], [3.0, 3.0]])  # (M, B)
    w_block = arc_weights("Inverse_Std", n_blocks, std)
    assert w_block.shape == (3, 2, 2)
    # arc 1, block 1: n = 2, sigma = (0.2, 0.4)
    np.testing.assert_allclose(w_block[1, 1], [np.sqrt(2) / 0.2, np.sqrt(2) / 0.4])


def test_arc_weights_unknown_weighting_raises():
    with pytest.raises(NotImplementedError):
        arc_weights("Other", np.ones(2), np.ones((2, 2)))


# --- global scope -----------------------------------------------------------------


def make_agg_df(o_true, edges, std=0.01, n_points=100, noise=None):
    t = np.array([o_true[e.j] - o_true[e.i] for e in edges])
    if noise is not None:
        t = t + noise
    return pd.DataFrame(
        {
            "i": [e.i for e in edges],
            "j": [e.j for e in edges],
            "n_points": n_points,
            "mean_x": t[:, 0],
            "std_x": std,
            "mean_y": t[:, 1],
            "std_y": std,
            "refdate": pd.Timestamp("2020-01-01"),
            "secdate": pd.Timestamp("2020-01-13"),
            "pol": "VV",
        }
    )


@pytest.mark.parametrize("reference_index", [0, 2, 4])
@pytest.mark.parametrize("estimator", [L2Estimator(), L1LinprogEstimator()])
@pytest.mark.parametrize("weighting", ["Inverse_Variance", "Inverse_Std"])
def test_global_scope_recovers_the_offsets_with_any_reference(
    synthetic, reference_index, estimator, weighting  # noqa: F811
):
    _, _, grid, output_paths, _ = synthetic
    n = 5
    edges = build_redundant_edges(n, 2)
    rng = np.random.default_rng(0)
    o_true = rng.normal(0, 0.05, (n, 2))
    agg_df = make_agg_df(o_true, edges)
    graph5 = _graph(n, edges)
    params = RedundantGraphParams(
        K=2,
        reference_index=reference_index,
        estimator=estimator,
        weighting=weighting,
        inversion_scope="global",
    )

    result = invert_graph(graph5, agg_df, params, grid, output_paths, 0.8)

    expected = o_true - o_true[reference_index]
    np.testing.assert_allclose(
        result.offsets_df[["o_x", "o_y"]].to_numpy(), expected, atol=1e-9
    )
    np.testing.assert_allclose(
        result.residuals_df[["res_x", "res_y"]].to_numpy(), 0.0, atol=1e-9
    )
    assert list(result.residuals_df["pol"].unique()) == ["VV"]


def test_l1_with_inverse_std_weights_ignores_one_outlier_arc(synthetic):  # noqa: F811
    _, _, grid, output_paths, _ = synthetic
    n = 5
    edges = build_redundant_edges(n, 3)
    rng = np.random.default_rng(2)
    o_true = rng.normal(0, 0.05, (n, 2))
    noise = np.zeros((len(edges), 2))
    noise[0] = 1.0  # an arc with a failed estimation
    agg_df = make_agg_df(o_true, edges, noise=noise)
    params = RedundantGraphParams(
        K=3,
        estimator=L1LinprogEstimator(),
        weighting="Inverse_Std",
        inversion_scope="global",
    )

    result = invert_graph(_graph(n, edges), agg_df, params, grid, output_paths, 0.8)

    # the L1 solution is the true one: the outlier arc has the only non-zero residual
    np.testing.assert_allclose(
        result.offsets_df[["o_x", "o_y"]].to_numpy(), o_true - o_true[0], atol=1e-9
    )
    res = result.residuals_df[["res_x", "res_y"]].to_numpy()
    np.testing.assert_allclose(res[0], 1.0, atol=1e-9)
    np.testing.assert_allclose(res[1:], 0.0, atol=1e-9)


def test_irls_non_convergence_warning_reaches_the_user(synthetic):  # noqa: F811
    _, _, grid, output_paths, _ = synthetic
    n = 5
    edges = build_redundant_edges(n, 2)
    rng = np.random.default_rng(1)
    o_true = rng.normal(0, 0.05, (n, 2))
    agg_df = make_agg_df(o_true, edges, noise=rng.normal(0, 0.01, (len(edges), 2)))
    graph5 = _graph(n, edges)
    params = RedundantGraphParams(
        K=2,
        estimator=L1IRLSEstimator(max_iterations=1, tolerance=1e-14),
        weighting="Uniform",
        inversion_scope="global",
    )

    with pytest.warns(RuntimeWarning, match="IRLS did not converge"):
        invert_graph(graph5, agg_df, params, grid, output_paths, 0.8)


def test_the_reference_index_must_be_in_range(synthetic):  # noqa: F811
    _, _, grid, output_paths, _ = synthetic
    edges = build_redundant_edges(3, 2)
    agg_df = make_agg_df(np.zeros((3, 2)), edges)
    params = RedundantGraphParams(K=2, reference_index=3, inversion_scope="global")
    with pytest.raises(AssertionError, match="reference_index"):
        invert_graph(_graph(3, edges), agg_df, params, grid, output_paths, 0.8)


# --- block scope ------------------------------------------------------------------


def test_block_scope_with_a_non_zero_reference_and_noise(synthetic):  # noqa: F811
    graph, agg_df, grid, output_paths, o_true = synthetic
    params = RedundantGraphParams(
        K=2,
        reference_index=2,
        estimator=L1LinprogEstimator(),
        weighting="Uniform",
        inversion_scope="block",
        block_size=20,
    )

    result = invert_graph(graph, agg_df, params, grid, output_paths, 0.8)

    np.testing.assert_allclose(
        result.offsets_df[["o_x", "o_y"]].to_numpy(),
        o_true - o_true[2],
        atol=1e-9,
    )
    assert result.o_blocks.shape == (4, result.block_binning.n_blocks, 2)
    np.testing.assert_allclose(result.o_blocks[2], 0.0, atol=1e-12)  # the reference


# --- per-image test and stack summary -----------------------------------------------


def make_offsets_df(o_x, o_y):
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=len(o_x), freq="12D"),
            "pol": "VV",
            "o_x": o_x,
            "o_y": o_y,
        }
    )


def test_per_image_test_is_relative_to_the_median_and_strict():
    p = PassFailParams(Omax=0.25)
    # exactly representable values; median of o_x is 0.5: Ôi = (-0.5, -0.25, 0, 0.25, 0.5)
    df = make_offsets_df([0.0, 0.25, 0.5, 0.75, 1.0], [0.0] * 5)

    out = add_per_image_test(df, p)

    np.testing.assert_allclose(out["O_x"], [-0.5, -0.25, 0.0, 0.25, 0.5])
    # |Ôi| = Omax is not < Omax (strict)
    assert out["Pass"].tolist() == [False, False, True, False, False]
    assert "O_x" not in df.columns  # the input is not modified


def test_per_image_test_does_not_depend_on_the_reference_image():
    p = PassFailParams()
    o_x = np.array([0.0, 0.03, -0.02, 0.01])
    o_y = np.array([0.0, 0.02, 0.0, -0.04])
    a = add_per_image_test(make_offsets_df(o_x, o_y), p)
    b = add_per_image_test(make_offsets_df(o_x - o_x[2], o_y - o_y[2]), p)  # other reference

    np.testing.assert_allclose(a[["O_x", "O_y"]], b[["O_x", "O_y"]], atol=1e-12)
    assert a["Pass"].tolist() == b["Pass"].tolist()


def test_per_image_test_fails_an_image_without_offset_and_y_counts():
    p = PassFailParams()
    df = make_offsets_df([0.0, np.nan, 0.0, 0.0], [0.0, 0.0, 0.5, 0.0])

    out = add_per_image_test(df, p)

    assert out["Pass"].tolist() == [True, False, False, True]  # NaN, and a y offset


def test_summarize_stack():
    p = PassFailParams()
    offsets_df = add_per_image_test(
        make_offsets_df([0.0, 0.02, -0.02, 0.0, 0.0], [0.0, 0.0, 0.0, 0.03, 0.0]), p
    )
    residuals_df = pd.DataFrame(
        {"pol": "VV", "res_x": [0.01, 0.03], "res_y": [0.0, 0.02]}
    )

    summary = summarize_stack(offsets_df, residuals_df)

    assert len(summary) == 1
    row = summary.iloc[0]
    assert (row["n_images"], row["n_arcs"]) == (5, 2)
    assert row["O_x_max"] == pytest.approx(0.02) and row["O_x_min"] == pytest.approx(-0.02)
    assert row["O_y_max"] == pytest.approx(0.03)
    assert row["res_x_mean"] == pytest.approx(0.02) and row["res_y_max"] == pytest.approx(0.02)
    assert row["max_abs_O"] == pytest.approx(0.03)
    assert bool(row["Pass"])


def test_summarize_stack_fails_if_one_image_fails():
    p = PassFailParams()
    offsets_df = add_per_image_test(make_offsets_df([0.0, 0.0, 0.5, 0.0, 0.0], [0.0] * 5), p)
    residuals_df = pd.DataFrame({"pol": "VV", "res_x": [0.0], "res_y": [0.0]})

    assert not bool(summarize_stack(offsets_df, residuals_df).iloc[0]["Pass"])


# --- consistency of agg_df with the graph ---------------------------------------------


def test_agg_df_rows_must_match_the_edges(synthetic):  # noqa: F811
    _, _, grid, output_paths, _ = synthetic
    edges = build_redundant_edges(4, 2)
    agg_df = make_agg_df(np.zeros((4, 2)), edges)
    params = RedundantGraphParams(K=2, weighting="Uniform", inversion_scope="global")

    invert_graph(_graph(4, edges), agg_df, params, grid, output_paths, 0.8)  # fine

    for bad in (agg_df.iloc[::-1], agg_df.iloc[:-1]):  # reordered, or a pair missing
        with pytest.raises(ValueError, match="do not match the edges"):
            invert_graph(_graph(4, edges), bad, params, grid, output_paths, 0.8)


@pytest.mark.parametrize("estimator", [L2Estimator(), L1LinprogEstimator(), L1IRLSEstimator()])
@pytest.mark.parametrize("weighting", ["Uniform", "Inverse_Variance"])
def test_global_scope_with_a_pair_without_estimate_raises_a_clear_error(
    synthetic, estimator, weighting  # noqa: F811
):
    _, _, grid, output_paths, _ = synthetic
    edges = build_redundant_edges(4, 2)
    agg_df = make_agg_df(np.zeros((4, 2)), edges)
    agg_df.loc[2, ["mean_x", "mean_y", "std_x", "std_y"]] = np.nan  # no point
    agg_df.loc[2, "n_points"] = 0
    params = RedundantGraphParams(
        K=2, estimator=estimator, weighting=weighting, inversion_scope="global"
    )

    with pytest.raises(ValueError, match=r"rows of agg_df\) \[2\]"):
        invert_graph(_graph(4, edges), agg_df, params, grid, output_paths, 0.8)
