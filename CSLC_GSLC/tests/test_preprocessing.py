"""Tests of the image preprocessing (preprocess_arr: percentile clipping and uint8)."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import rasterio

from coregistration.graph import Graph
from coregistration.grid import Grid
from coregistration.params import (
    GSLCProductInputPath,
    ImagePreprocessingParams,
    IntermediatePaths,
    opera_cslc_product_path,
)
from coregistration.completion import fingerprint, to_plain
from coregistration.preprocessing import image_zoom, node_fingerprint, preprocess_arr, preprocess_nodes
from tests.test_pixel_scope import make_synthetic_graph


def make_image(values):
    return np.asarray(values, dtype=np.float32)


def test_nodata_mask_is_the_nan_of_the_array():
    arr = make_image([[1.0, 2.0], [3.0, 4.0]])
    arr[0, 1] = np.nan

    _, mask = preprocess_arr(arr, percentile=0)

    np.testing.assert_array_equal(mask, [[False, True], [False, False]])


def test_uint8_is_stretched_to_1_255_with_0_as_nodata():
    arr = make_image(np.linspace(1, 100, 100).reshape(10, 10))
    arr[0, 0] = np.nan

    out, mask = preprocess_arr(arr, percentile=0, as_uint8=True)

    assert out.dtype == np.uint8
    assert out[0, 0] == 0 and mask[0, 0]
    valid = out[~mask]
    assert valid.min() == 1 and valid.max() == 255


def test_float_nodata_is_set_to_the_lowest_value():
    arr = make_image(np.linspace(2, 10, 9).reshape(3, 3))
    arr[1, 1] = np.nan

    out, mask = preprocess_arr(arr, percentile=0, as_uint8=False)

    assert out.dtype == np.float32
    assert out[1, 1] == pytest.approx(2.0)  # vmin
    assert out[~mask].min() == pytest.approx(2.0)


def test_input_is_not_modified():
    arr = make_image(np.linspace(1, 100, 100).reshape(10, 10))
    arr[0, 0] = np.nan
    before = arr.copy()

    preprocess_arr(arr, percentile=5, as_uint8=False)
    preprocess_arr(arr, percentile=5, as_uint8=True)

    np.testing.assert_array_equal(arr, before)


def test_percentile_clipping():
    values = np.arange(1, 101, dtype=float)
    values[-1] = 1e6  # outlier
    arr = make_image(values.reshape(10, 10))

    out, _ = preprocess_arr(arr, percentile=5, as_uint8=False)

    assert out.max() < 1e6 and out.max() == pytest.approx(np.percentile(values, 95))


def test_constant_image_raises():
    with pytest.raises(ValueError, match="no dynamic range"):
        preprocess_arr(make_image(np.full((4, 4), 2.0)))


def test_image_without_valid_pixel_raises():
    with pytest.raises(ValueError, match="no dynamic range"):
        preprocess_arr(make_image(np.full((4, 4), np.nan)))


def test_invalid_percentile_raises():
    arr = make_image(np.arange(1, 17, dtype=float).reshape(4, 4))
    with pytest.raises(AssertionError):
        preprocess_arr(arr, percentile=-1)
    with pytest.raises(AssertionError):
        preprocess_arr(arr, percentile=101)


# --- products with or without the azimuth carrier phase and flattening phase ----------


def test_opera_cslc_product_path():
    product = opera_cslc_product_path("prod_VV_v1", Path("dir/file.h5"), "VV")

    assert product.complex_backscatter_path == 'NETCDF:"dir/file.h5"://data/VV'
    assert product.azimuth_carrier_phase_path == 'NETCDF:"dir/file.h5"://data/azimuth_carrier_phase'
    assert product.flattening_phase_path == 'NETCDF:"dir/file.h5"://data/flattening_phase'
    assert product.has_phase_layers


def test_opera_cslc_product_path_without_the_phase_layers():
    product = opera_cslc_product_path("prod_VV_v1", Path("dir/file.h5"), "VV", use_phase_layers=False)

    assert product.complex_backscatter_path == 'NETCDF:"dir/file.h5"://data/VV'
    assert product.azimuth_carrier_phase_path is None and product.flattening_phase_path is None
    assert not product.has_phase_layers


@pytest.mark.parametrize("missing", ["azimuth", "flattening"])
def test_a_product_with_one_phase_path_missing_has_no_phase_layers(missing):
    product = GSLCProductInputPath(
        "prod_VV_v1",
        "VV",
        "x",
        None if missing == "azimuth" else "a",
        None if missing == "flattening" else "f",
    )

    assert not product.has_phase_layers


def test_the_node_fingerprint_depends_on_the_use_of_the_phase_layers(tmp_path):
    params = ImagePreprocessingParams()
    with_layers = make_synthetic_graph(tmp_path, n_nodes=2, K=1).nodes[0]
    without = dataclasses.replace(
        with_layers,
        product_path=opera_cslc_product_path(
            with_layers.product_id, tmp_path / "0.h5", "VV", use_phase_layers=False
        ),
    )

    assert node_fingerprint(params, with_layers) != node_fingerprint(params, without)


@pytest.mark.parametrize(
    "azimuth, flattening", [(None, None), ("a", None), (None, "f")]
)
def test_preprocess_nodes_without_both_phase_paths_takes_the_plain_scale(
    tmp_path, azimuth, flattening
):
    rng = np.random.default_rng(0)
    amplitude = rng.uniform(1, 100, (8, 8)).astype(np.float32)
    complex_image = (amplitude * np.exp(1j * rng.uniform(0, 6, (8, 8)))).astype(np.complex64)
    complex_image[0, 0] = np.nan
    tif = tmp_path / "complex.tif"
    profile = dict(driver="GTiff", height=8, width=8, count=1, dtype="complex64")
    with rasterio.open(tif, "w", **profile) as dst:
        dst.write(complex_image, 1)
    # the "product" is a tif with the complex image; the phase paths are never opened
    graph = make_synthetic_graph(tmp_path, n_nodes=2, K=1)
    graph = Graph(
        [
            dataclasses.replace(
                node,
                product_path=GSLCProductInputPath(node.product_id, "VV", str(tif), azimuth, flattening),
            )
            for node in graph.nodes
        ],
        graph.edges,
    )
    paths = IntermediatePaths(tmp_path / "inter")
    grid = Grid(rasterio.Affine.identity(), (8, 8), None, None)
    params = ImagePreprocessingParams(scale="amplitude", percentile=0, as_uint8=False)

    with pytest.warns(UserWarning, match="plain amplitude"):
        preprocess_nodes(graph, grid, params, paths)

    node = graph.nodes[0]
    with rasterio.open(paths.get_backscatter_path(node, "VV")) as src:
        image = src.read(1)
    with rasterio.open(paths.get_mask_path(node, "VV")) as src:
        mask = src.read(1).astype(bool)
    expected = np.abs(complex_image)  # plain amplitude: no zoom, no filter
    assert mask[0, 0] and mask.sum() == 1
    valid = ~mask
    np.testing.assert_allclose(image[valid], expected[valid], rtol=1e-6)
    assert image[0, 0] == pytest.approx(expected[valid].min())  # nodata is vmin for float32


# --- images kept on the zoomed grid (decimate=False) ---------------------------------


def test_the_default_decimate_is_not_part_of_the_fingerprint(tmp_path):
    # images preprocessed before the parameter existed stay valid
    params = ImagePreprocessingParams()
    node = make_synthetic_graph(tmp_path, n_nodes=2, K=1).nodes[0]
    plain = to_plain(params)
    del plain["decimate"]

    assert node_fingerprint(params, node) == fingerprint(plain, node.product_id, True)
    assert node_fingerprint(dataclasses.replace(params, decimate=False), node) != node_fingerprint(params, node)


def test_image_zoom_is_the_zoom_only_for_images_kept_on_the_zoomed_grid(tmp_path):
    nodes = make_synthetic_graph(tmp_path, n_nodes=2, K=1).nodes
    no_layers = dataclasses.replace(
        nodes[0], product_path=opera_cslc_product_path(nodes[0].product_id, tmp_path / "0.h5", "VV", False)
    )
    kept = ImagePreprocessingParams(zoom=3, decimate=False)

    assert image_zoom(nodes, ImagePreprocessingParams(zoom=3)) == 1
    assert image_zoom(nodes, kept) == 3
    assert image_zoom([no_layers], kept) == 1  # plain amplitude: no zoom
    with pytest.raises(ValueError, match="different zoom"):
        image_zoom([nodes[0], no_layers], kept)


def write_product_with_phase_layers(tmp_path, shape=(24, 40)):
    rng = np.random.default_rng(0)
    slc = (rng.uniform(1, 10, shape) * np.exp(1j * rng.uniform(0, 6, shape))).astype(np.complex64)
    slc[:2, :] = np.nan  # nodata rows
    transform = rasterio.Affine(5.0, 0, 100.0, 0, -10.0, 200.0)
    paths = {}
    for name, data, dtype in [("slc", slc, "complex64"), ("azimuth", np.zeros(shape), "float64"), ("flattening", np.zeros(shape), "float64")]:
        paths[name] = str(tmp_path / f"{name}.tif")
        profile = dict(driver="GTiff", height=shape[0], width=shape[1], count=1, dtype=dtype, transform=transform)
        with rasterio.open(paths[name], "w", **profile) as dst:
            dst.write(data, 1)
    return slc, transform, paths


@pytest.mark.parametrize("decimate", [True, False])
def test_preprocess_nodes_writes_the_image_on_the_grid_or_on_the_zoomed_grid(tmp_path, decimate):
    slc, transform, paths = write_product_with_phase_layers(tmp_path)
    graph = make_synthetic_graph(tmp_path, n_nodes=2, K=1)
    graph = Graph(
        [
            dataclasses.replace(
                node,
                product_path=GSLCProductInputPath(
                    node.product_id, "VV", paths["slc"], paths["azimuth"], paths["flattening"]
                ),
            )
            for node in graph.nodes
        ],
        graph.edges,
    )
    grid = Grid(transform, slc.shape, None, None)
    params = ImagePreprocessingParams(percentile=0, as_uint8=False, decimate=decimate)
    inter = IntermediatePaths(tmp_path / "inter")

    preprocess_nodes(graph, grid, params, inter)

    node = graph.nodes[0]
    with rasterio.open(inter.get_backscatter_path(node, "VV")) as src:
        image, image_transform = src.read(1), src.transform
    with rasterio.open(inter.get_mask_path(node, "VV")) as src:
        mask, mask_transform = src.read(1).astype(bool), src.transform
    expected_grid = grid if decimate else grid.zoomed(2)
    assert image.shape == mask.shape == expected_grid.shape
    assert image_transform == mask_transform == expected_grid.transform
    k = 1 if decimate else 2
    assert mask[: 2 * k].all() and not mask[2 * k :].any()  # the nodata rows only
    if not decimate:
        valid = ~np.isnan(slc)
        np.testing.assert_allclose(image[::2, ::2][valid], np.abs(slc)[valid], rtol=1e-4)
