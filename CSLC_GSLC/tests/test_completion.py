"""Tests of the completion markers and of the skipping of the steps already done."""

import dataclasses
import time

import numpy as np
import pytest
import rasterio

from coregistration import karios_run
from coregistration.completion import (
    StaleOutputsError,
    atomic_write,
    fingerprint,
    is_done,
    mark_done,
    read_marker,
)
from coregistration.grid import Grid
from coregistration.karios_run import check_karios_done, run_karios
from coregistration.params import (
    ImagePreprocessingParams,
    IntermediatePaths,
    KariosParams,
    OutputPaths,
    default_karios_runtime_kwargs,
)
from coregistration.preprocessing import (
    build_edge_masks,
    check_preprocessing_done,
    node_fingerprint,
    preprocess_nodes,
)
from tests.test_pixel_scope import make_synthetic_graph


# --- completion.py ----------------------------------------------------------------


def test_fingerprint_depends_on_the_parameters():
    a = ImagePreprocessingParams(scale="amplitude", percentile=1, as_uint8=True)
    same = ImagePreprocessingParams(scale="amplitude", percentile=1, as_uint8=True)
    other = dataclasses.replace(a, percentile=2)

    assert fingerprint(a, "x") == fingerprint(same, "x")
    assert fingerprint(a, "x") != fingerprint(other, "x")
    assert fingerprint(a, "x") != fingerprint(a, "y")


def test_fingerprint_of_the_karios_parameters():
    assert fingerprint(KariosParams()) == fingerprint(KariosParams())
    changed_runtime = KariosParams(
        runtime_kwargs={**default_karios_runtime_kwargs(), "pixel_size": 5.0}
    )
    assert fingerprint(KariosParams()) != fingerprint(changed_runtime)
    # a change inside the KARIOS processing configuration
    changed = KariosParams()
    changed.processing_configuration.klt_configuration.minDistance = 11
    assert fingerprint(KariosParams()) != fingerprint(changed)


def test_marker(tmp_path):
    marker = tmp_path / "x.done"
    assert read_marker(marker) is None and not is_done(marker, "a")
    mark_done(marker, "a")
    assert is_done(marker, "a") and not is_done(marker, "b")


def test_atomic_write_replaces_on_success_and_keeps_the_old_file_on_failure(tmp_path):
    path = tmp_path / "out.txt"
    with atomic_write(path) as tmp:
        tmp.write_text("first")
    assert path.read_text() == "first"

    with pytest.raises(RuntimeError):
        with atomic_write(path) as tmp:
            tmp.write_text("partial")
            raise RuntimeError("killed")
    assert path.read_text() == "first"
    assert not list(tmp_path.glob("*.tmp"))


# --- edge masks -------------------------------------------------------------------

PROFILE = dict(driver="GTiff", height=4, width=4, count=1, dtype="uint8")


def make_preprocessed_nodes(tmp_path):
    graph = make_synthetic_graph(tmp_path, n_nodes=3, K=2)  # arcs 01, 02, 12
    paths = IntermediatePaths(tmp_path / "inter")
    for node in graph.nodes:
        with rasterio.open(paths.get_mask_path(node, "VV"), "w", **PROFILE) as dst:
            dst.write(np.zeros((4, 4), dtype=np.uint8), 1)
        mark_done(paths.get_node_done_path(node, "VV"), f"fp-{node.product_id}")
    return graph, paths


def edge_mask_times(graph, paths):
    return [
        paths.get_edge_mask_path(graph.nodes[e.i], graph.nodes[e.j], "VV").stat().st_mtime_ns
        for e in graph.edges
    ]


def test_edge_masks_are_skipped_unless_a_node_changed_or_force(tmp_path):
    graph, paths = make_preprocessed_nodes(tmp_path)
    build_edge_masks(graph, paths)
    first = edge_mask_times(graph, paths)

    time.sleep(0.02)
    build_edge_masks(graph, paths)
    assert edge_mask_times(graph, paths) == first  # nothing rebuilt

    # node 1 was preprocessed again with other parameters: its edges (01 and 12)
    mark_done(paths.get_node_done_path(graph.nodes[1], "VV"), "other")
    time.sleep(0.02)
    build_edge_masks(graph, paths)
    after = edge_mask_times(graph, paths)
    assert after[0] > first[0] and after[2] > first[2] and after[1] == first[1]

    time.sleep(0.02)
    build_edge_masks(graph, paths, force=True)
    assert all(a > b for a, b in zip(edge_mask_times(graph, paths), after))


def test_an_interrupted_edge_mask_is_redone(tmp_path):
    graph, paths = make_preprocessed_nodes(tmp_path)
    build_edge_masks(graph, paths)
    edge = graph.edges[0]
    node1, node2 = graph.nodes[edge.i], graph.nodes[edge.j]
    # a run killed during the write leaves no marker (and a truncated file)
    paths.get_edge_mask_done_path(node1, node2, "VV").unlink()
    paths.get_edge_mask_path(node1, node2, "VV").write_bytes(b"truncated")

    build_edge_masks(graph, paths)

    with rasterio.open(paths.get_edge_mask_path(node1, node2, "VV")) as src:
        assert src.read(1).shape == (4, 4)


# --- preprocessing of the nodes -----------------------------------------------------


def test_preprocess_nodes_skips_a_node_done_with_the_same_parameters(tmp_path):
    graph = make_synthetic_graph(tmp_path, n_nodes=3, K=2)
    paths = IntermediatePaths(tmp_path / "inter")
    params = ImagePreprocessingParams(scale="amplitude", percentile=1, as_uint8=True)
    for node in graph.nodes:  # already preprocessed
        paths.get_backscatter_path(node, "VV").write_bytes(b"image")
        paths.get_mask_path(node, "VV").write_bytes(b"mask")
        mark_done(
            paths.get_node_done_path(node, "VV"), node_fingerprint(params, node)
        )
    grid = Grid(None, (4, 4), None, None)

    # the products do not exist: any attempt to preprocess a node would fail
    preprocess_nodes(graph, grid, params, paths)

    from rasterio.errors import RasterioIOError

    with pytest.raises(RasterioIOError):
        preprocess_nodes(graph, grid, dataclasses.replace(params, percentile=2), paths)
    with pytest.raises(RasterioIOError):
        preprocess_nodes(graph, grid, params, paths, force=True)


# --- KARIOS -----------------------------------------------------------------------


@pytest.fixture
def fake_karios(monkeypatch):
    calls = {"process": 0, "redo_ce_plot": 0, "fail_ce_plot": False}

    class FakeAPI:
        def __init__(self, processing_configuration, runtime_configuration):
            pass

        def process(self, **kwargs):
            calls["process"] += 1
            return None, None, None

    def fake_redo_ce_outputs(api, match_result, accuracy, edge_dir):
        calls["redo_ce_plot"] += 1
        if calls["fail_ce_plot"]:
            raise RuntimeError("CE plot failed")

    monkeypatch.setattr(karios_run, "KariosAPI", FakeAPI)
    monkeypatch.setattr(karios_run, "redo_ce_outputs", fake_redo_ce_outputs)
    return calls


def test_run_karios_skips_edges_done_and_redoes_when_needed(tmp_path, fake_karios):
    graph, inter = make_preprocessed_nodes(tmp_path)
    build_edge_masks(graph, inter)
    out = OutputPaths(tmp_path / "out")
    params = KariosParams()
    other_runtime = {**default_karios_runtime_kwargs(), "pixel_size": 5.0}
    n_edges = len(graph.edges)

    run_karios(graph, inter, out, params)
    assert fake_karios["process"] == n_edges
    write_points_csvs(graph, out)  # what the real KARIOS writes

    run_karios(graph, inter, out, params)
    assert fake_karios["process"] == n_edges  # all skipped

    # other KARIOS parameters
    run_karios(graph, inter, out, KariosParams(runtime_kwargs=other_runtime))
    assert fake_karios["process"] == 2 * n_edges
    write_points_csvs(graph, out)

    # an input image was preprocessed again with other parameters: the edges of node 1
    # (01 and 12) are redone
    mark_done(inter.get_node_done_path(graph.nodes[1], "VV"), "other")
    run_karios(graph, inter, out, KariosParams(runtime_kwargs=other_runtime))
    assert fake_karios["process"] == 2 * n_edges + 2
    write_points_csvs(graph, out)

    run_karios(graph, inter, out, params, force=True)
    assert fake_karios["process"] == 3 * n_edges + 2


def test_run_karios_redoes_an_edge_whose_matching_points_were_deleted(tmp_path, fake_karios):
    graph, inter = make_preprocessed_nodes(tmp_path)
    build_edge_masks(graph, inter)
    out = OutputPaths(tmp_path / "out")
    run_karios(graph, inter, out, KariosParams())
    write_points_csvs(graph, out)
    edge = graph.edges[-1]
    out.get_karios_points_csv(graph.nodes[edge.i], graph.nodes[edge.j], "VV").unlink()

    before = fake_karios["process"]
    run_karios(graph, inter, out, KariosParams())
    assert fake_karios["process"] == before + 1  # only that edge


def test_karios_image_downsampling_is_refused(tmp_path, fake_karios):
    graph, inter = make_preprocessed_nodes(tmp_path)
    build_edge_masks(graph, inter)
    out = OutputPaths(tmp_path / "out")
    params = KariosParams()
    params.processing_configuration.image_downsampling_configuration.ratio = 2

    with pytest.raises(ValueError, match="downsampling"):
        run_karios(graph, inter, out, params)
    assert fake_karios["process"] == 0
    with pytest.raises(ValueError, match="downsampling"):
        check_karios_done(graph, params, inter, out)


def test_a_karios_edge_whose_ce_plot_failed_is_not_done(tmp_path, fake_karios):
    graph, inter = make_preprocessed_nodes(tmp_path)
    build_edge_masks(graph, inter)
    out = OutputPaths(tmp_path / "out")
    fake_karios["fail_ce_plot"] = True

    with pytest.raises(RuntimeError, match="CE plot failed"):
        run_karios(graph, inter, out, KariosParams())
    edge = graph.edges[0]
    assert not out.get_karios_done_path(graph.nodes[edge.i], graph.nodes[edge.j], "VV").exists()

    fake_karios["fail_ce_plot"] = False
    before = fake_karios["process"]
    run_karios(graph, inter, out, KariosParams())
    assert fake_karios["process"] == before + len(graph.edges)  # nothing was skipped


# --- a crash during a recomputation must not leave a valid-looking marker -------------


def test_crash_while_redoing_an_edge_mask_does_not_leave_the_old_marker(tmp_path, monkeypatch):
    graph, paths = make_preprocessed_nodes(tmp_path)
    build_edge_masks(graph, paths)
    node1_marker = paths.get_node_done_path(graph.nodes[1], "VV")

    # node 1 changes, and the rebuild of its edge masks crashes
    mark_done(node1_marker, "other")
    from coregistration import preprocessing

    def crash(path):
        raise RuntimeError("killed")

    monkeypatch.setattr(preprocessing, "atomic_write", crash)
    with pytest.raises(RuntimeError, match="killed"):
        build_edge_masks(graph, paths)
    monkeypatch.undo()

    # back to the first parameters of node 1: the old marker of edge 0-1 would match,
    # but its mask was being rewritten and must be rebuilt
    mark_done(node1_marker, "fp-prod1")
    time.sleep(0.02)
    before = edge_mask_times(graph, paths)
    build_edge_masks(graph, paths)
    after = edge_mask_times(graph, paths)
    # the crash happened on the first edge of node 1 (0-1): it is rebuilt, the others
    # (0-2, and 1-2 which was not reached) still hold valid masks and are skipped
    assert after[0] > before[0]
    assert after[1] == before[1] and after[2] == before[2]


def test_crash_while_redoing_karios_with_other_parameters_does_not_leave_the_old_marker(
    tmp_path, fake_karios
):
    graph, inter = make_preprocessed_nodes(tmp_path)
    build_edge_masks(graph, inter)
    out = OutputPaths(tmp_path / "out")
    params_a = KariosParams()
    params_b = KariosParams(
        runtime_kwargs={**default_karios_runtime_kwargs(), "pixel_size": 5.0}
    )
    run_karios(graph, inter, out, params_a)  # done with A
    write_points_csvs(graph, out)  # what the real KARIOS writes

    fake_karios["fail_ce_plot"] = True
    with pytest.raises(RuntimeError):
        run_karios(graph, inter, out, params_b)  # B crashes on the first edge
    fake_karios["fail_ce_plot"] = False

    # the first edge now holds partial results of B: running A must not skip it
    before = fake_karios["process"]
    run_karios(graph, inter, out, params_a)
    assert fake_karios["process"] == before + 1  # only the edge that crashed is redone


def test_preprocess_node_with_a_deleted_image_is_redone_even_with_a_matching_marker(tmp_path):
    from rasterio.errors import RasterioIOError

    graph = make_synthetic_graph(tmp_path, n_nodes=3, K=2)
    paths = IntermediatePaths(tmp_path / "inter")
    params = ImagePreprocessingParams(scale="amplitude", percentile=1, as_uint8=True)
    grid = Grid(None, (4, 4), None, None)
    for node in graph.nodes:
        paths.get_backscatter_path(node, "VV").write_bytes(b"image")
        paths.get_mask_path(node, "VV").write_bytes(b"mask")
        mark_done(paths.get_node_done_path(node, "VV"), node_fingerprint(params, node))
    preprocess_nodes(graph, grid, params, paths)  # all skipped

    paths.get_mask_path(graph.nodes[1], "VV").unlink()  # marker still matches

    # the product does not exist: reading it is attempted, which proves the node was not
    # skipped (and the failure is the one of opening the missing product)
    with pytest.raises(RasterioIOError):
        preprocess_nodes(graph, grid, params, paths)


def test_crash_while_redoing_a_node_with_other_parameters_does_not_leave_the_old_marker(
    tmp_path,
):
    from rasterio.errors import RasterioIOError

    graph = make_synthetic_graph(tmp_path, n_nodes=3, K=2)
    paths = IntermediatePaths(tmp_path / "inter")
    params_a = ImagePreprocessingParams(scale="amplitude", percentile=1, as_uint8=True)
    params_b = dataclasses.replace(params_a, percentile=2)
    grid = Grid(None, (4, 4), None, None)
    node = graph.nodes[0]
    paths.get_backscatter_path(node, "VV").write_bytes(b"image of A")
    paths.get_mask_path(node, "VV").write_bytes(b"mask of A")
    marker = paths.get_node_done_path(node, "VV")
    mark_done(marker, node_fingerprint(params_a, node))
    single_node_graph = type(graph)([node, graph.nodes[1]], graph.edges[:1])

    # B starts on the node and crashes (the product cannot be read)
    with pytest.raises(RasterioIOError):
        preprocess_nodes(single_node_graph, grid, params_b, paths)
    assert not marker.exists()

    # the files may be partly those of B: A must not skip the node because of the old marker
    with pytest.raises(RasterioIOError):
        preprocess_nodes(single_node_graph, grid, params_a, paths)


# --- checks that the inputs of a step are up to date ---------------------------------

IMG_PARAMS = ImagePreprocessingParams(scale="amplitude", percentile=1, as_uint8=True)


def make_fully_preprocessed(tmp_path):
    graph = make_synthetic_graph(tmp_path, n_nodes=3, K=2)
    paths = IntermediatePaths(tmp_path / "inter")
    for node in graph.nodes:
        for path in (paths.get_backscatter_path(node, "VV"), paths.get_mask_path(node, "VV")):
            with rasterio.open(path, "w", **PROFILE) as dst:
                dst.write(np.zeros((4, 4), dtype=np.uint8), 1)
        mark_done(
            paths.get_node_done_path(node, "VV"), node_fingerprint(IMG_PARAMS, node)
        )
    build_edge_masks(graph, paths)
    return graph, paths


def test_check_preprocessing_done(tmp_path):
    graph, paths = make_fully_preprocessed(tmp_path)

    check_preprocessing_done(graph, IMG_PARAMS, paths)  # up to date

    # other parameters, with the step skipped
    with pytest.raises(StaleOutputsError, match="Step.PREPROCESS"):
        check_preprocessing_done(graph, dataclasses.replace(IMG_PARAMS, percentile=2), paths)

    # an image deleted
    paths.get_backscatter_path(graph.nodes[2], "VV").unlink()
    with pytest.raises(StaleOutputsError, match="image"):
        check_preprocessing_done(graph, IMG_PARAMS, paths)


def test_check_preprocessing_done_detects_an_edge_mask_made_from_other_nodes(tmp_path):
    graph, paths = make_fully_preprocessed(tmp_path)
    # node 1 was preprocessed again (other content of its marker), edge masks not rebuilt
    mark_done(paths.get_node_done_path(graph.nodes[1], "VV"), "changed")

    with pytest.raises(StaleOutputsError):
        check_preprocessing_done(graph, IMG_PARAMS, paths)


def write_points_csvs(graph, out):
    for edge in graph.edges:
        out.get_karios_points_csv(graph.nodes[edge.i], graph.nodes[edge.j], "VV").write_text(
            "x0;y0;dx;dy;score\n"
        )


def test_check_karios_done(tmp_path, fake_karios):
    graph, inter = make_preprocessed_nodes(tmp_path)
    build_edge_masks(graph, inter)
    out = OutputPaths(tmp_path / "out")
    params = KariosParams()

    with pytest.raises(StaleOutputsError, match="Step.KARIOS"):  # not run yet
        check_karios_done(graph, params, inter, out)

    run_karios(graph, inter, out, params)
    write_points_csvs(graph, out)  # what the real KARIOS writes
    check_karios_done(graph, params, inter, out)  # up to date

    other = KariosParams(runtime_kwargs={**default_karios_runtime_kwargs(), "pixel_size": 5.0})
    with pytest.raises(StaleOutputsError):  # other parameters
        check_karios_done(graph, other, inter, out)

    edge = graph.edges[0]
    csv = out.get_karios_points_csv(graph.nodes[edge.i], graph.nodes[edge.j], "VV")
    csv.unlink()
    with pytest.raises(StaleOutputsError):  # matching points deleted
        check_karios_done(graph, params, inter, out)
    csv.write_text("x0;y0;dx;dy;score\n")

    # an input of KARIOS was preprocessed again
    mark_done(inter.get_node_done_path(graph.nodes[1], "VV"), "changed")
    with pytest.raises(StaleOutputsError):
        check_karios_done(graph, params, inter, out)


def test_a_karios_run_that_did_not_finish_is_detected(tmp_path, fake_karios):
    graph, inter = make_preprocessed_nodes(tmp_path)
    build_edge_masks(graph, inter)
    out = OutputPaths(tmp_path / "out")
    fake_karios["fail_ce_plot"] = True
    with pytest.raises(RuntimeError):
        run_karios(graph, inter, out, KariosParams())
    write_points_csvs(graph, out)  # KARIOS had written a (partial) CSV

    with pytest.raises(StaleOutputsError):
        check_karios_done(graph, KariosParams(), inter, out)


# --- what the KARIOS fingerprint depends on -------------------------------------------


def test_karios_fingerprint_ignores_plot_settings_and_confidence_threshold(tmp_path):
    from coregistration.karios_run import karios_fingerprint

    graph, inter = make_preprocessed_nodes(tmp_path)
    build_edge_masks(graph, inter)
    n1, n2 = graph.nodes[0], graph.nodes[1]

    def fp(params):
        return karios_fingerprint(params, inter, n1, n2, "VV")

    reference = fp(KariosParams())
    assert fp(KariosParams()) == reference

    # plot settings and the confidence threshold: no new matching
    params = KariosParams()
    params.processing_configuration.ce_plot_configuration.ce_scatter_colormap = "viridis"
    params.processing_configuration.accuracy_analysis_configuration.confidence_threshold = 0.5
    assert fp(params) == reference

    # matching parameters: new matching
    params = KariosParams()
    params.processing_configuration.klt_configuration.matching_winsize = 32
    assert fp(params) != reference
    params = KariosParams()
    params.processing_configuration.shift_image_processing_configuration.bias_correction_min_threshold = 3
    assert fp(params) != reference
    params = KariosParams(runtime_kwargs={**default_karios_runtime_kwargs(), "laplacian_power": 2})
    assert fp(params) != reference


def test_fingerprint_of_a_set_does_not_depend_on_its_order():
    # tuples of strings hash differently from run to run in a set: use a frozenset of
    # strings in two orders
    assert fingerprint({"b", "a", "c"}) == fingerprint({"c", "a", "b"})
    assert fingerprint({"a", "b"}) != fingerprint({"a", "c"})
