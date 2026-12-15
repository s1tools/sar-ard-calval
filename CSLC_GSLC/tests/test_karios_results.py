"""Tests of the reading of the KARIOS matching points and of the pair statistics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from coregistration.karios_run import aggregate_karios_results, read_arc_points
from coregistration.params import KariosParams, OutputPaths, PassFailParams
from tests.test_pixel_scope import make_synthetic_graph


def write_points_csv(graph, output_paths, edge_index, df):
    edge = graph.edges[edge_index]
    node1, node2 = graph.nodes[edge.i], graph.nodes[edge.j]
    path = output_paths.get_karios_points_csv(node1, node2, "VV")
    df.to_csv(path, sep=";", index=False)


def make_graph_with_points(tmp_path: Path, dfs):
    graph = make_synthetic_graph(tmp_path, n_nodes=3, K=2)  # 3 arcs
    output_paths = OutputPaths(tmp_path / "out")
    for k, df in enumerate(dfs):
        write_points_csv(graph, output_paths, k, df)
    return graph, output_paths


def points(dx, dy, score):
    n = len(dx)
    return pd.DataFrame(
        {
            "x0": np.arange(n, dtype=float),
            "y0": np.zeros(n),
            "dx": dx,
            "dy": dy,
            "score": score,
        }
    )


def test_read_arc_points_confidence_filter(tmp_path):
    df = points([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.9, 0.8, 0.5])
    graph, output_paths = make_graph_with_points(tmp_path, [df, df, df])

    all_points = read_arc_points(graph, output_paths, confidence_threshold=0.0)
    kept = read_arc_points(graph, output_paths, confidence_threshold=0.8)

    assert [len(p) for p in all_points] == [3, 3, 3]
    # strictly above the threshold, as KARIOS does
    assert [len(p) for p in kept] == [1, 1, 1]
    assert kept[0]["dx"].tolist() == [1.0]


def test_aggregate_uses_the_points_with_the_row_down_convention(tmp_path):
    # positive dy (towards the rows) stays positive in the statistics
    df = points([0.01, 0.03, 9.0], [0.02, 0.06, 9.0], [0.9, 0.9, 0.1])  # last: low score
    graph, output_paths = make_graph_with_points(tmp_path, [df, df, df])

    agg = aggregate_karios_results(
        graph, output_paths, PassFailParams(), KariosParams()
    )

    assert len(agg) == 3
    row = agg.iloc[0]
    assert row["n_points"] == 2  # the point with the low score is left out
    np.testing.assert_allclose(row["mean_x"], 0.02)
    np.testing.assert_allclose(row["mean_y"], 0.04)  # not -0.04
    np.testing.assert_allclose(row["std_x"], 0.01)  # population std, as KARIOS
    np.testing.assert_allclose(row["std_y"], 0.02)
    assert bool(row["Pass"])


def test_aggregate_pair_without_point_does_not_pass(tmp_path):
    good = points([0.0, 0.0], [0.0, 0.0], [0.9, 0.9])
    empty = points([0.0], [0.0], [0.1])  # no point above the threshold
    graph, output_paths = make_graph_with_points(tmp_path, [good, empty, good])

    agg = aggregate_karios_results(
        graph, output_paths, PassFailParams(), KariosParams()
    )

    assert agg["Pass"].tolist() == [True, False, True]
    assert agg.loc[1, "n_points"] == 0
    assert np.isnan(agg.loc[1, ["mean_x", "mean_y", "std_x", "std_y"]].to_numpy(float)).all()


# thresholds: |mean| < 0.1 and std < 0.2, in x and in y
@pytest.mark.parametrize(
    "dx, dy, expected",
    [
        ([0.0, 0.0], [0.0, 0.0], True),
        ([0.15, 0.15], [0.0, 0.0], False),  # only the x mean
        ([0.0, 0.0], [0.15, 0.15], False),  # only the y mean
        ([-0.3, 0.3], [0.0, 0.0], False),  # only the x std (0.3)
        ([0.0, 0.0], [-0.3, 0.3], False),  # only the y std (0.3)
        ([0.0, 0.0], [-0.15, 0.15], True),  # y std 0.15 < 0.2
        ([-0.15, 0.15], [0.0, 0.0], True),
        ([0.0, 0.0], [-0.1, -0.1], False),  # |mean| = 0.1 is not < 0.1 (strict)
    ],
)
def test_pair_test_checks_each_statistic(tmp_path, dx, dy, expected):
    df = points(dx, dy, [0.9] * len(dx))
    graph, output_paths = make_graph_with_points(tmp_path, [df, df, df])

    agg = aggregate_karios_results(graph, output_paths, PassFailParams(), KariosParams())

    assert agg["Pass"].tolist() == [expected] * 3


def test_read_arc_points_divides_the_positions_and_offsets_by_the_image_zoom(tmp_path):
    df = points([1.0, 2.0], [0.5, -1.0], [0.9, 0.9])
    df["x0"] = [10.0, 20.0]
    df["y0"] = [30.0, 40.0]
    graph, output_paths = make_graph_with_points(tmp_path, [df, df, df])

    out = read_arc_points(graph, output_paths, confidence_threshold=0.8, image_zoom=2)

    np.testing.assert_allclose(out[0]["x0"], [5.0, 10.0])
    np.testing.assert_allclose(out[0]["y0"], [15.0, 20.0])
    np.testing.assert_allclose(out[0]["dx"], [0.5, 1.0])
    np.testing.assert_allclose(out[0]["dy"], [0.25, -0.5])
    assert out[0]["score"].tolist() == [0.9, 0.9]  # the score is not a position


def test_aggregate_with_the_image_zoom_gives_offsets_in_pixels_of_the_grid(tmp_path):
    df = points([0.04, 0.08], [0.02, 0.06], [0.9, 0.9])
    graph, output_paths = make_graph_with_points(tmp_path, [df, df, df])

    plain = aggregate_karios_results(graph, output_paths, PassFailParams(), KariosParams())
    zoomed = aggregate_karios_results(graph, output_paths, PassFailParams(), KariosParams(), image_zoom=2)

    for col in ["mean_x", "std_x", "mean_y", "std_y"]:
        np.testing.assert_allclose(zoomed[col], plain[col] / 2)
