"""Common grid of the products and binning of offset fields on blocks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import rasterio
import rasterio.coords
import rasterio.crs
import rasterio.transform
import rasterio.warp
from affine import Affine
from rasterio.crs import CRS

from coregistration.graph import Node


@dataclass(frozen=True)
class Grid:
    transform: Affine
    shape: tuple[int, int]
    crs: CRS
    bounds: rasterio.coords.BoundingBox

    def zoomed(self, factor: int) -> Grid:
        """
        Grid of the image zoomed by an integer factor (resample.zoom): factor times more rows
        and columns, pixels factor times smaller, and the pixel [factor * i, factor * j] is
        centered on the pixel [i, j] of this grid.
        """
        if factor == 1:
            return self
        shift = 0.5 - 0.5 / factor  # in pixels of this grid: the zoomed pixel 0 is centered on the pixel 0
        transform = self.transform * Affine.translation(shift, shift) * Affine.scale(1 / factor)
        shape = (self.shape[0] * factor, self.shape[1] * factor)
        left, bottom, right, top = rasterio.transform.array_bounds(*shape, transform)
        return Grid(transform, shape, self.crs, rasterio.coords.BoundingBox(left, bottom, right, top))

    @property
    def bounds_4326(self) -> rasterio.coords.BoundingBox:
        if self.crs == rasterio.crs.CRS.from_epsg(4326):
            return self.bounds
        else:
            bounds_4326 = rasterio.warp.transform_bounds(
                self.crs,
                rasterio.crs.CRS.from_epsg(4326),
                self.bounds.left,
                self.bounds.bottom,
                self.bounds.right,
                self.bounds.top,
            )
            return rasterio.coords.BoundingBox(*bounds_4326)


@dataclass(frozen=True)
class BlockBinning:
    """
    Regular grid of square blocks (tiles) of block_size x block_size pixels covering
    an image of the given shape. Everything is in pixel space. The blocks are in
    row-major order (block index = block_row * n_block_cols + block_col). The blocks
    at the right and bottom edges can be smaller than block_size.
    """

    shape: tuple[int, int]
    """
    (rows, cols) of the image.
    """
    block_size: int

    @property
    def n_block_rows(self) -> int:
        return int(np.ceil(self.shape[0] / self.block_size))

    @property
    def n_block_cols(self) -> int:
        return int(np.ceil(self.shape[1] / self.block_size))

    @property
    def n_blocks(self) -> int:
        return self.n_block_rows * self.n_block_cols

    @property
    def centroids(self) -> np.ndarray:
        """
        Pixel coordinates (x = column, y = row) of the centroid of each block, shape
        (n_blocks, 2). Pixel-edge coordinates are used: (0, 0) is the upper left
        corner of the image. The centroid of a block cut by the image edge is the one
        of the part inside the image.
        """
        row_edges = np.minimum(
            np.arange(self.n_block_rows + 1) * self.block_size, self.shape[0]
        )
        col_edges = np.minimum(
            np.arange(self.n_block_cols + 1) * self.block_size, self.shape[1]
        )
        rows = (row_edges[:-1] + row_edges[1:]) / 2
        cols = (col_edges[:-1] + col_edges[1:]) / 2

        cc, rr = np.meshgrid(cols, rows)
        return np.column_stack([cc.ravel(), rr.ravel()])

    def block_index(self, x0: np.ndarray, y0: np.ndarray) -> np.ndarray:
        """
        Index of the block containing each pixel position (x0: column, y0: row).
        Positions outside the image are clipped to the nearest block.
        """
        block_row = np.clip(
            (np.asarray(y0) // self.block_size).astype(int), 0, self.n_block_rows - 1
        )
        block_col = np.clip(
            (np.asarray(x0) // self.block_size).astype(int), 0, self.n_block_cols - 1
        )
        return block_row * self.n_block_cols + block_col

    def bin_offsets(self, points: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Average the offset field of one pair on the blocks. The matching points of
        KARIOS vary from pair to pair, so binning them on a common grid gives
        estimates at the same spatial positions on all the pairs.

        Args:
            points: matching points with columns x0, y0 (pixel position in the image)
                and dx, dy (offsets in pixels).

        Returns:
            means: array of shape (n_blocks, 2) with the mean (dx, dy) of each block,
                NaN for blocks without any point.
            counts: array of shape (n_blocks,) with the number of points in each block.
        """
        block_idx = self.block_index(points["x0"].to_numpy(), points["y0"].to_numpy())

        count = np.bincount(block_idx, minlength=self.n_blocks).astype(float)
        has_points = count > 0
        out = np.full((self.n_blocks, 2), np.nan)
        for k, col in enumerate(("dx", "dy")):
            sums = np.bincount(
                block_idx, weights=points[col].to_numpy(), minlength=self.n_blocks
            )
            out[has_points, k] = sums[has_points] / count[has_points]
        return out, count.astype(int)

    def to_maps(self, values: np.ndarray) -> np.ndarray:
        """
        Reshape values defined on the blocks, shape (A, n_blocks, ...), to maps of
        shape (A, n_block_rows, n_block_cols, ...).
        """
        return values.reshape(
            values.shape[0], self.n_block_rows, self.n_block_cols, *values.shape[2:]
        )


def get_common_grid(graph_nodes: list[Node]) -> Grid:
    """
    loop on opera products, read the transform, shape, crs and bounds of the complex
    backscatter (georeferencing is read by rasterio with the NETCDF driver).
    Check that they are all the same, and return the common grid.
    """
    grids = []
    for node in graph_nodes:
        with rasterio.open(node.product_path.complex_backscatter_path, "r") as src:
            grids.append(Grid(src.transform, src.shape, src.crs, src.bounds))

    assert all([grid == grids[0] for grid in grids]), "Products are not on the same grid"

    return grids[0]


def stack_pixel_offsets(
    points: list[pd.DataFrame], shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Gather the offset fields of the pairs on the pixels where at least one pair has a
    matching point. Positions must be integer pixels (as written by KARIOS) and
    unique within a pair.

    Args:
        points: one DataFrame per pair, with columns x0, y0 (pixel position) and dx, dy
            (offsets in pixels).
        shape: (rows, cols) of the image.

    Returns:
        positions: array (P, 2) of the (x = column, y = row) of the pixels.
        t: array (M, P, 2) with the (dx, dy) of each pair at each pixel, NaN where the
            pair has no point.
    """
    n_cols = shape[1]
    keys = [
        df["y0"].to_numpy().astype(np.int64) * n_cols + df["x0"].to_numpy().astype(np.int64)
        for df in points
    ]
    all_keys = np.unique(np.concatenate(keys))
    t = np.full((len(points), len(all_keys), 2), np.nan)
    for arc, (df, key) in enumerate(zip(points, keys)):
        t[arc, np.searchsorted(all_keys, key)] = df[["dx", "dy"]].to_numpy()
    positions = np.column_stack([all_keys % n_cols, all_keys // n_cols])
    return positions, t
