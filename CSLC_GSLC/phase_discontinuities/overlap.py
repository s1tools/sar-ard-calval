"""
Common grid of two bursts and their overlap, without resampling.

The CSLC-S1 bursts of a swath are on grids of the same CRS and pixel size whose origins differ
by a whole number of pixels, so the pixels of the bursts are copied (not resampled) into a
common grid. All the positions are integer (row, col) origins in the pixel frame of a
reference grid; an array "at origin (r, c)" has its pixel [0, 0] at the pixel (r, c) of the
frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from affine import Affine
from numpy.typing import NDArray

Origin = tuple[int, int]
"""(row, col) of the pixel [0, 0] of an array in a pixel frame."""


def grid_origin(transform: Affine, reference: Affine, tolerance: float = 1e-3) -> Origin:
    """
    (row, col) of the pixel [0, 0] of the grid `transform` in the pixel frame of the grid
    `reference`. Raises ValueError if the grids are not related by a translation of a whole
    number of pixels (same pixel size, same rotation, origins on the same pixel lattice);
    `tolerance` is in pixels.
    """
    if any(
        not np.isclose(getattr(transform, k), getattr(reference, k), rtol=0, atol=1e-9)
        for k in "abde"
    ):
        raise ValueError(f"The grids do not have the same pixel size or rotation: {transform} / {reference}")
    if reference.b != 0 or reference.d != 0:
        raise ValueError("The grids must be aligned with the axes")
    col = (transform.c - reference.c) / reference.a
    row = (transform.f - reference.f) / reference.e
    if abs(col - round(col)) > tolerance or abs(row - round(row)) > tolerance:
        raise ValueError(
            f"The origins are not related by a whole number of pixels (row {row}, col {col})"
        )
    return int(round(row)), int(round(col))


@dataclass(frozen=True)
class CommonGrid:
    transform: Affine
    shape: tuple[int, int]
    origins: tuple[Origin, ...]
    """Origin of each input grid in the pixel frame of this grid (so non-negative)."""


def common_grid(transforms: list[Affine], shapes: list[tuple[int, int]]) -> CommonGrid:
    """Union of the bounds of the grids (same pixel size, related by translations)."""
    reference = transforms[0]
    origins = [grid_origin(t, reference) for t in transforms]
    row0 = min(r for r, _ in origins)
    col0 = min(c for _, c in origins)
    rows = max(r + s[0] for (r, _), s in zip(origins, shapes)) - row0
    cols = max(c + s[1] for (_, c), s in zip(origins, shapes)) - col0
    transform = reference @ Affine.translation(col0, row0)
    return CommonGrid(
        transform, (rows, cols), tuple((r - row0, c - col0) for r, c in origins)
    )


def paste(dst: NDArray, dst_origin: Origin, src: NDArray, src_origin: Origin) -> None:
    """Copy src into dst where they intersect (both positioned in the same pixel frame)."""
    r0 = max(dst_origin[0], src_origin[0])
    c0 = max(dst_origin[1], src_origin[1])
    r1 = min(dst_origin[0] + dst.shape[0], src_origin[0] + src.shape[0])
    c1 = min(dst_origin[1] + dst.shape[1], src_origin[1] + src.shape[1])
    if r0 >= r1 or c0 >= c1:
        return
    dst[r0 - dst_origin[0] : r1 - dst_origin[0], c0 - dst_origin[1] : c1 - dst_origin[1]] = src[
        r0 - src_origin[0] : r1 - src_origin[0], c0 - src_origin[1] : c1 - src_origin[1]
    ]


def to_grid(src: NDArray, src_origin: Origin, shape: tuple[int, int], fill) -> NDArray:
    """Array of the grid `shape` (origin (0, 0)) filled with `fill`, with src copied in."""
    out = np.full(shape, fill, dtype=src.dtype)
    paste(out, (0, 0), src, src_origin)
    return out


def bounding_window(mask: NDArray[np.bool_]) -> tuple[Origin, tuple[int, int]]:
    """Origin and shape of the smallest window containing all the True pixels of mask."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        raise ValueError("The mask has no True pixel")
    return (int(rows[0]), int(cols[0])), (int(rows[-1] - rows[0] + 1), int(cols[-1] - cols[0] + 1))


@dataclass(frozen=True)
class Overlap:
    grid: CommonGrid
    """Minimal grid containing the overlap."""
    mask: NDArray[np.bool_]
    """Overlap (True where both validity masks are True), on `grid`."""
    burst_masks: tuple[NDArray[np.bool_], ...]
    """The overlap on the grid of each burst. The pixels of `mask` and of each burst mask are
    in the same order (row-major): image[mask] = burst_image[burst_mask]."""


def find_overlap(
    transforms: list[Affine], validity_masks: list[NDArray[np.bool_]]
) -> Overlap:
    """
    Overlap of the validity masks (True = valid) of grids related by translations: the
    masks are copied in the union grid, intersected, and the union grid is cropped to the
    smallest window containing the overlap. Also returns the overlap on the grid of each burst.
    """
    shapes = [m.shape for m in validity_masks]
    union = common_grid(transforms, shapes)
    overlap = np.ones(union.shape, dtype=bool)
    for mask, origin in zip(validity_masks, union.origins):
        overlap &= to_grid(mask, origin, union.shape, False)

    (row, col), shape = bounding_window(overlap)
    overlap = overlap[row : row + shape[0], col : col + shape[1]]
    grid = CommonGrid(
        union.transform @ Affine.translation(col, row),
        shape,
        tuple((r - row, c - col) for r, c in union.origins),
    )
    burst_masks = tuple(
        to_grid(overlap, (-r, -c), mask.shape, False)  # the burst pixel [0, 0] is at (r, c)
        for mask, (r, c) in zip(validity_masks, grid.origins)
    )
    return Overlap(grid, overlap, burst_masks)
