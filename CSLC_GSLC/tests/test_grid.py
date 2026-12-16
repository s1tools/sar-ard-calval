"""Tests of BlockBinning (blocks in pixel space)."""

import numpy as np
import pandas as pd
import pytest

from affine import Affine

from coregistration.grid import BlockBinning, Grid

# image of 25 rows x 45 columns, blocks of 20: 2 block rows (20 + 5), 3 block cols
# (20 + 20 + 5)
BINNING = BlockBinning((25, 45), 20)


def test_number_of_blocks():
    assert (BINNING.n_block_rows, BINNING.n_block_cols, BINNING.n_blocks) == (2, 3, 6)
    # exact multiple: no extra block
    assert BlockBinning((40, 60), 20).n_blocks == 6


def test_block_index_x_is_the_column_and_y_the_row():
    # block index = block_row * n_block_cols + block_col
    x0 = np.array([0, 19, 20, 44, 0, 44])
    y0 = np.array([0, 0, 0, 0, 24, 24])
    np.testing.assert_array_equal(BINNING.block_index(x0, y0), [0, 0, 1, 2, 3, 5])
    # x = 25 (block column 1), y = 3 (block row 0): not the other way round
    assert BINNING.block_index(np.array([25]), np.array([3]))[0] == 1


def test_block_index_clips_positions_outside_the_image():
    x0 = np.array([-5, 1000, 10, 10])
    y0 = np.array([10, 10, -3, 1000])
    np.testing.assert_array_equal(BINNING.block_index(x0, y0), [0, 2, 0, 3])


def test_bin_offsets_means_and_counts():
    points = pd.DataFrame(
        {
            "x0": [1, 2, 30, 44],
            "y0": [1, 2, 5, 24],
            "dx": [0.1, 0.3, 1.0, 5.0],
            "dy": [-0.1, -0.3, 2.0, 7.0],
        }
    )

    means, counts = BINNING.bin_offsets(points)

    assert counts.tolist() == [2, 1, 0, 0, 0, 1]
    np.testing.assert_allclose(means[0], [0.2, -0.2])
    np.testing.assert_allclose(means[1], [1.0, 2.0])
    np.testing.assert_allclose(means[5], [5.0, 7.0])
    assert np.isnan(means[[2, 3, 4]]).all()


def test_centroids_of_the_blocks_cut_by_the_image_edge():
    c = BINNING.centroids  # (x = column, y = row), pixel-edge coordinates

    assert c.shape == (6, 2)
    np.testing.assert_allclose(c[0], [10.0, 10.0])
    np.testing.assert_allclose(c[1], [30.0, 10.0])
    np.testing.assert_allclose(c[2], [42.5, 10.0])  # columns 40 to 45
    np.testing.assert_allclose(c[3], [10.0, 22.5])  # rows 20 to 25
    np.testing.assert_allclose(c[5], [42.5, 22.5])


def test_to_maps_follows_the_block_order():
    values = np.arange(2 * 6 * 2, dtype=float).reshape(2, 6, 2)  # (A, n_blocks, 2)

    maps = BINNING.to_maps(values)

    assert maps.shape == (2, 2, 3, 2)
    # block (block_row 1, block_col 2) is the block index 1 * 3 + 2 = 5
    np.testing.assert_array_equal(maps[:, 1, 2], values[:, 5])
    np.testing.assert_array_equal(maps[:, 0, 1], values[:, 1])


@pytest.mark.parametrize("block_size", [1, 7, 100])
def test_every_pixel_is_in_a_valid_block(block_size):
    binning = BlockBinning((25, 45), block_size)
    yy, xx = np.mgrid[0:25, 0:45]
    idx = binning.block_index(xx.ravel(), yy.ravel())
    assert idx.min() == 0 and idx.max() == binning.n_blocks - 1
    assert len(np.unique(idx)) == binning.n_blocks


def test_zoomed_grid_pixel_centers_follow_the_samples_of_the_zoom():
    grid = Grid(Affine(5.0, 0, 100.0, 0, -10.0, 200.0), (24, 40), None, None)

    zoomed = grid.zoomed(2)

    assert zoomed.shape == (48, 80)
    assert (zoomed.transform.a, zoomed.transform.e) == (2.5, -5.0)
    # the zoomed pixel [2 i, 2 j] is centered on the pixel [i, j] (resample.zoom keeps the samples)
    for i, j in [(0, 0), (3, 7), (23, 39)]:
        assert zoomed.transform * (2 * j + 0.5, 2 * i + 0.5) == grid.transform * (j + 0.5, i + 0.5)
    # the zoomed image covers the same area, up to a quarter of a pixel at the borders
    assert zoomed.bounds.left == pytest.approx(grid.transform.c + 5.0 * 0.25)
    assert zoomed.bounds.top == pytest.approx(grid.transform.f - 10.0 * 0.25)


def test_zoomed_grid_with_factor_one_is_the_grid():
    grid = Grid(Affine(5.0, 0, 100.0, 0, -10.0, 200.0), (24, 40), None, None)

    assert grid.zoomed(1) is grid
