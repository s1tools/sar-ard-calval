"""Preparation of the KARIOS inputs: preprocessed images and validity masks."""

from __future__ import annotations

import warnings

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.windows import Window
from tqdm import tqdm

from coregistration.completion import (
    StaleOutputsError,
    atomic_write,
    fingerprint,
    is_done,
    mark_done,
    read_marker,
    to_plain,
)
from coregistration.graph import Graph, Node
from coregistration.grid import Grid
from coregistration.params import GSLCProductInputPath, ImagePreprocessingParams, IntermediatePaths
from coregistration.resample import detect_plain, detect_tiled, remove_phases


def preprocess_arr(
    arr: NDArray[np.float32],
    percentile: float = 1,
    as_uint8: bool = True,
) -> tuple[NDArray, NDArray[np.bool_]]:
    """
    Percentile clipping of the detected image (amplitude, intensity or dB, see
    resample.detect), then conversion to uint8 (optional).
    Nodata values are NaNs in the array, the mask is True on nodata.
    For uint8, the valid values are stretched to 1 - 255 and the nodata is 0.
    Otherwise (float32), nodata is set to the lowest percentile value.
    """
    assert percentile >= 0 and percentile <= 100

    mask = np.isnan(arr)

    vmin, vmax = np.nanpercentile(arr, (percentile, 100 - percentile))
    if not vmax > vmin:  # also true for NaN (no valid pixel)
        raise ValueError(
            f"The image has no dynamic range between the percentiles {percentile} and "
            f"{100 - percentile} (vmin={vmin}, vmax={vmax}): constant or empty image"
        )
    # clip to percentile
    arr = np.clip(arr, vmin, vmax)

    # Then convert to uint8, by stretching to 1 - 255 and making 0 the nodata value
    if as_uint8:
        arr = 254 / (vmax - vmin) * (arr - vmin) + 1
        arr[mask] = 0
        arr = arr.astype(np.uint8)
    else:
        arr[mask] = vmin

    return arr, mask


# --- Compression / layout options ---
# Shared GTiff creation options: tiled layout + multithreaded compression
BASE_CREATION_OPTIONS = {
    "driver": "GTiff",
    "tiled": True,
    "blockxsize": 256,
    "blockysize": 256,
    "BIGTIFF": "IF_SAFER",
    "NUM_THREADS": "ALL_CPUS",
}

# uint8 image: DEFLATE + horizontal differencing predictor (PREDICTOR=2)
IMAGE_UINT8_COMPRESSION = {"compress": "deflate", "zlevel": 6, "predictor": 2}
# float32 image: DEFLATE + floating-point predictor (PREDICTOR=3)
IMAGE_FLOAT_COMPRESSION = {"compress": "deflate", "zlevel": 6, "predictor": 3}
# mask: mostly constant values, DEFLATE without predictor is enough and compresses very well
MASK_COMPRESSION = {"compress": "deflate", "zlevel": 9, "predictor": 1}


def make_output_profile(grid: Grid, *, dtype, nodata, compression):
    """Build an output profile on the grid, with tiling and compression options."""
    profile = dict(BASE_CREATION_OPTIONS)
    profile.update(compression)
    profile.update(
        dtype=dtype,
        nodata=nodata,
        crs=grid.crs,
        transform=grid.transform,
        height=grid.shape[0],
        width=grid.shape[1],
        count=1,
    )
    return profile


def node_fingerprint(img_params: ImagePreprocessingParams, node: Node) -> str:
    """
    What the preprocessed image and mask of the node depend on: the parameters, the product,
    and whether the phase layers are used (zoom, filter and decimation) or not.
    """
    plain = to_plain(img_params)
    if plain["decimate"]:
        # the default is not part of the fingerprint: images preprocessed before the
        # parameter existed stay valid
        del plain["decimate"]
    return fingerprint(plain, node.product_id, node.product_path.has_phase_layers)


def image_zoom(nodes: list[Node], img_params: ImagePreprocessingParams) -> int:
    """
    Zoom factor of the preprocessed images with respect to the grid: img_params.zoom if the
    images are kept on the zoomed grid (decimate=False) and the products have the phase
    layers, otherwise 1. It is the factor by which the KARIOS matching points are divided
    to get pixels of the grid. All the products must give the same factor.
    """
    zooms = {
        1 if img_params.decimate or not node.product_path.has_phase_layers else img_params.zoom
        for node in nodes
    }
    if len(zooms) != 1:
        raise ValueError(f"The products need different zoom factors: {sorted(zooms)}")
    return zooms.pop()


def edge_mask_fingerprint(
    intermediate_paths: IntermediatePaths, node1: Node, node2: Node, pol: str
) -> str:
    """What the mask of the pair depends on: the preprocessing of its two nodes."""
    return fingerprint(
        "edge_mask",
        read_marker(intermediate_paths.get_node_done_path(node1, pol)),
        read_marker(intermediate_paths.get_node_done_path(node2, pol)),
    )


def check_preprocessing_done(
    graph: Graph,
    img_params: ImagePreprocessingParams,
    intermediate_paths: IntermediatePaths,
) -> None:
    """
    Check that the preprocessed images, masks and edge masks of the graph exist and were
    made with img_params (completion markers). Raises StaleOutputsError otherwise, so
    that a later step does not silently use inputs that are missing or made with other
    parameters.
    """
    stale = []
    for node in graph.unique_nodes:
        pol = node.product_path.polarization
        if not (
            is_done(intermediate_paths.get_node_done_path(node, pol), node_fingerprint(img_params, node))
            and intermediate_paths.get_backscatter_path(node, pol).exists()
            and intermediate_paths.get_mask_path(node, pol).exists()
        ):
            stale.append(f"image {node.short_id}")
    for edge in graph.edges:
        node1, node2 = graph.nodes[edge.i], graph.nodes[edge.j]
        pol = node1.product_path.polarization
        if not (
            is_done(
                intermediate_paths.get_edge_mask_done_path(node1, node2, pol),
                edge_mask_fingerprint(intermediate_paths, node1, node2, pol),
            )
            and intermediate_paths.get_edge_mask_path(node1, node2, pol).exists()
        ):
            stale.append(f"mask {node1.short_id}-{node2.short_id}")
    if stale:
        raise StaleOutputsError(
            f"{len(stale)} preprocessed inputs are missing or were made with other "
            f"parameters (first: {', '.join(stale[:3])}): run the preprocessing step "
            "(Step.PREPROCESS)"
        )


def _detect_with_phase_layers(
    product: GSLCProductInputPath, grid: Grid, img_params: ImagePreprocessingParams
) -> NDArray[np.float32]:
    """
    Detected image of the product (resample.detect_tiled): the three layers are read window
    by window, the azimuth carrier phase and the flattening phase are removed. The shape
    is the one of the grid, or zoom times larger if img_params.decimate is False.
    """
    assert product.has_phase_layers
    with (
        rasterio.open(product.complex_backscatter_path, "r") as slc_src,
        rasterio.open(product.azimuth_carrier_phase_path, "r") as azimuth_src,
        rasterio.open(product.flattening_phase_path, "r") as flattening_src,
    ):
        for layer in (slc_src, azimuth_src, flattening_src):
            if layer.shape != grid.shape:
                raise ValueError(
                    f"The layers of {product.product_id} have shape {layer.shape}, "
                    f"not the one of the grid {grid.shape}"
                )

        def get_slc(rows: slice, cols: slice) -> NDArray[np.complex64]:
            window = Window.from_slices(rows, cols)
            slc = slc_src.read(1, window=window)
            if np.isnan(slc).all():  # outside the burst: the phase layers are not needed
                return slc
            return remove_phases(
                slc,
                azimuth_src.read(1, window=window),
                flattening_src.read(1, window=window),
            )

        return detect_tiled(
            get_slc,
            grid.shape,
            factor=img_params.zoom,
            scale=img_params.scale,
            sigma=img_params.sigma,
            decimate=img_params.decimate,
        )


def _detect_without_phase_layers(
    product: GSLCProductInputPath, grid: Grid, img_params: ImagePreprocessingParams
) -> NDArray[np.float32]:
    """Plain amplitude, intensity or dB of the complex backscatter (no zoom, no filter)."""
    with rasterio.open(product.complex_backscatter_path, "r") as src:
        if src.shape != grid.shape:
            raise ValueError(
                f"{product.product_id} has shape {src.shape}, not the one of the grid {grid.shape}"
            )
        slc = src.read(1)
    return detect_plain(slc, img_params.scale)


def preprocess_nodes(
    graph: Graph,
    grid: Grid,
    img_params: ImagePreprocessingParams,
    intermediate_paths: IntermediatePaths,
    force: bool = False,
) -> None:
    """
    For each node of the graph, preprocess the complex backscatter, save image and
    nodata mask. The azimuth carrier phase and the flattening phase are removed from the
    complex backscatter, which is detected without aliasing (zoom, modulus, Gaussian filter
    and decimation, see resample.detect_tiled) in the scale of img_params, then clipped to
    percentiles. With img_params.decimate False, the images stay on the zoomed grid (zoom
    times larger, written with the grid.zoomed georeferencing, see image_zoom). If the product has no azimuth carrier phase path or no flattening phase
    path (see GSLCProductInputPath), the plain amplitude, intensity or dB is taken
    (resample.detect_plain, with a warning).
    A node is skipped if it was already preprocessed with the same
    parameters and product (completion marker, see completion.py), unless force.
    """
    for node in tqdm(graph.unique_nodes):
        pol = node.product_path.polarization
        image_path = intermediate_paths.get_backscatter_path(node, pol)
        mask_path = intermediate_paths.get_mask_path(node, pol)
        marker = intermediate_paths.get_node_done_path(node, pol)
        fp = node_fingerprint(img_params, node)
        if (
            not force
            and is_done(marker, fp)
            and image_path.exists()
            and mask_path.exists()
        ):
            continue
        marker.unlink(missing_ok=True)  # not done until the end of this node

        product = node.product_path
        if product.has_phase_layers:
            detected = _detect_with_phase_layers(product, grid, img_params)
            node_grid = grid if img_params.decimate else grid.zoomed(img_params.zoom)
        else:
            warnings.warn(
                f"{node.product_id}: the path of the azimuth carrier phase or of the "
                f"flattening phase is None: plain {img_params.scale} of the complex "
                "backscatter, without zoom (zoom, sigma and decimate are ignored)"
            )
            detected = _detect_without_phase_layers(product, grid, img_params)
            node_grid = grid

        arr_preprocessed, mask = preprocess_arr(
            detected,
            percentile=img_params.percentile,
            as_uint8=img_params.as_uint8,
        )

        # image profile
        if img_params.as_uint8:
            # TODO do you actually need to have 0 as nodata ?
            profile = make_output_profile(
                node_grid, dtype="uint8", nodata=0, compression=IMAGE_UINT8_COMPRESSION
            )
        else:
            profile = make_output_profile(
                node_grid, dtype="float32", nodata=None, compression=IMAGE_FLOAT_COMPRESSION
            )

        with atomic_write(image_path) as tmp:
            with rasterio.open(tmp, "w", **profile) as dst:
                dst.write(arr_preprocessed, 1)

        # mask profile
        profile_mask = make_output_profile(
            node_grid, dtype="uint8", nodata=None, compression=MASK_COMPRESSION
        )
        with atomic_write(mask_path) as tmp:
            with rasterio.open(tmp, "w", **profile_mask) as dst:
                dst.write(mask.astype(np.uint8), 1)

        mark_done(marker, fp)  # last: the node is done


def build_edge_masks(
    graph: Graph, intermediate_paths: IntermediatePaths, force: bool = False
) -> None:
    """
    Loop on edges: build the validity mask of each pair
    (True where both images are valid). An edge mask is skipped if it was already built
    from the same preprocessed nodes (completion markers), unless force.
    """
    for edge in tqdm(graph.edges):
        start_node = graph.nodes[edge.i]
        stop_node = graph.nodes[edge.j]

        pol = start_node.product_path.polarization
        assert pol == stop_node.product_path.polarization

        edge_mask_path = intermediate_paths.get_edge_mask_path(start_node, stop_node, pol)
        marker = intermediate_paths.get_edge_mask_done_path(start_node, stop_node, pol)
        fp = edge_mask_fingerprint(intermediate_paths, start_node, stop_node, pol)
        if not force and is_done(marker, fp) and edge_mask_path.exists():
            continue
        marker.unlink(missing_ok=True)  # not done until the end of this edge

        # read mask for each node
        with rasterio.open(
            intermediate_paths.get_mask_path(start_node, pol), "r"
        ) as src:
            start_mask = src.read(1).astype(np.bool_)
            start_profile = src.profile

        with rasterio.open(intermediate_paths.get_mask_path(stop_node, pol), "r") as src:
            stop_mask = src.read(1).astype(np.bool_)
            stop_profile = src.profile

        # check that profiles match
        assert start_profile == stop_profile

        # make validity mask
        validity_mask = ~(start_mask | stop_mask)

        # write validity mask for edge
        with atomic_write(edge_mask_path) as tmp:
            with rasterio.open(tmp, "w", **start_profile) as dst:
                dst.write(validity_mask.astype(np.uint8), 1)
        mark_done(marker, fp)
