"""Outputs of the inversions with different graph parameters (one folder per parameters)."""

import json

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from coregistration import inversion_run
from coregistration.grid import Grid
from coregistration.inversion import L1LinprogEstimator, L2Estimator
from coregistration.inversion_run import run_inversion
from coregistration.params import KariosParams, OutputPaths, PassFailParams, RedundantGraphParams, graph_params_hash
from tests.test_pixel_scope import make_synthetic_graph
from tests.test_reference_computation import write_noisy_points

SHAPE = (60, 80)


def test_hash_is_stable_and_depends_on_every_parameter():
    base = RedundantGraphParams(K=2, inversion_scope="block", block_size=20)

    assert graph_params_hash(base) == graph_params_hash(
        RedundantGraphParams(K=2, inversion_scope="block", block_size=20)
    )
    others = [
        RedundantGraphParams(K=3, inversion_scope="block", block_size=20),
        RedundantGraphParams(K=2, inversion_scope="block", block_size=40),
        RedundantGraphParams(K=2, inversion_scope="block", block_size=20, reference_index=1),
        RedundantGraphParams(K=2, inversion_scope="block", block_size=20, weighting="Uniform"),
        RedundantGraphParams(K=2, inversion_scope="block", block_size=20, estimator=L1LinprogEstimator()),
    ]
    hashes = {graph_params_hash(base)} | {graph_params_hash(p) for p in others}
    assert len(hashes) == 1 + len(others)


@pytest.fixture
def points(tmp_path, monkeypatch):
    """Matching points of the pairs of the graph K=3 (those of K=2 are a subset)."""
    monkeypatch.setattr(inversion_run, "check_karios_done", lambda *args, **kwargs: None)
    output_paths = OutputPaths(tmp_path / "out")
    graph3 = make_synthetic_graph(tmp_path, n_nodes=4, K=3)
    write_noisy_points(
        graph3, output_paths, np.random.default_rng(0), SHAPE, [600] * len(graph3.edges)
    )
    return output_paths, tmp_path


def run(output_paths, tmp_path, graph_params, pass_fail_params=PassFailParams()):
    graph = make_synthetic_graph(tmp_path, n_nodes=4, K=graph_params.K)
    return run_inversion(
        graph,
        graph_params,
        Grid(None, SHAPE, None, None),
        None,
        output_paths,
        pass_fail_params,
        KariosParams(),
        "T093",
        show=False,
    )


def test_each_graph_parameters_has_its_folder_with_all_the_outputs(points):
    output_paths, tmp_path = points
    params_k2 = RedundantGraphParams(K=2, estimator=L2Estimator(), inversion_scope="block", block_size=20)
    params_k3 = RedundantGraphParams(K=3, estimator=L1LinprogEstimator(), inversion_scope="block", block_size=20)

    run_k2 = run(output_paths, tmp_path, params_k2)
    run_k3 = run(output_paths, tmp_path, params_k3)

    assert run_k2.paths.inversion_dir != run_k3.paths.inversion_dir
    for run_, params in [(run_k2, params_k2), (run_k3, params_k3)]:
        folder = run_.paths.inversion_dir
        assert folder.parent == output_paths.summary_dir
        assert folder.name == f"inversion_summary_{graph_params_hash(params)}"
        for name in [
            "graph_params.json",
            "stats_per_pair.csv",
            "residuals_per_pair.csv",
            "offsets_per_image.csv",
            "stats_summary.csv",
            "offset_pairs.png",
            "offset_per_image.png",
            "offset_maps_VV.npz",
        ]:
            assert (folder / name).exists(), name
        assert any((folder / "offset_maps").iterdir())
    # nothing else in the summary folder, and the pair statistics follow the graph
    assert sorted(p.name for p in output_paths.summary_dir.iterdir()) == sorted(
        [run_k2.paths.inversion_dir.name, run_k3.paths.inversion_dir.name]
    )
    assert len(run_k2.agg_df) == 5 and len(run_k3.agg_df) == 6


def test_graph_params_are_saved_as_json(points):
    output_paths, tmp_path = points
    params = RedundantGraphParams(
        K=2, estimator=L1LinprogEstimator(), weighting="Uniform", inversion_scope="block", block_size=20
    )

    result = run(output_paths, tmp_path, params)

    saved = json.loads(result.paths.graph_params_json.read_text())
    assert saved["K"] == 2 and saved["weighting"] == "Uniform"
    assert saved["inversion_scope"] == "block" and saved["block_size"] == 20
    assert saved["estimator"]["__class__"] == "L1LinprogEstimator"


def test_a_run_with_other_parameters_does_not_overwrite_the_first(points):
    output_paths, tmp_path = points
    params_a = RedundantGraphParams(K=2, weighting="Uniform", inversion_scope="block", block_size=20)
    params_b = RedundantGraphParams(K=2, weighting="Inverse_Variance", inversion_scope="block", block_size=20)

    first = run(output_paths, tmp_path, params_a)
    before = first.paths.offsets_per_image_csv.read_bytes()
    run(output_paths, tmp_path, params_b)

    assert first.paths.offsets_per_image_csv.read_bytes() == before
    assert len(list(output_paths.summary_dir.glob("inversion_summary_*"))) == 2


def test_failure_message_names_the_folder(points):
    output_paths, tmp_path = points
    params = RedundantGraphParams(K=2, weighting="Uniform", inversion_scope="block", block_size=20)
    permissive = PassFailParams(pair_max_offset_mean=10, pair_max_offset_std=10, Omax=10)
    result = run(output_paths, tmp_path, params, permissive)

    assert result.failure_message() is None
    result.agg_df.loc[0, "Pass"] = False

    message = result.failure_message()
    assert message.startswith(result.paths.inversion_dir.name) and "1 pairs do not pass" in message
