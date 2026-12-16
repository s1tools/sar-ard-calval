import numpy as np
import pytest
from affine import Affine

from phase_discontinuities import overlap


def grid(x0, y0, a=5.0, e=-10.0):
    return Affine(a, 0, x0, 0, e, y0)


def test_grid_origin_translation():
    ref = grid(1000.0, 5000.0)
    # 3 columns east and 4 rows south
    assert overlap.grid_origin(grid(1015.0, 4960.0), ref) == (4, 3)
    assert overlap.grid_origin(grid(985.0, 5020.0), ref) == (-2, -3)


def test_grid_origin_rejects_other_grids():
    ref = grid(1000.0, 5000.0)
    with pytest.raises(ValueError, match="pixel size"):
        overlap.grid_origin(grid(1000.0, 5000.0, a=5.5), ref)
    with pytest.raises(ValueError, match="whole number"):
        overlap.grid_origin(grid(1002.5, 5000.0), ref)
    with pytest.raises(ValueError, match="pixel size or rotation"):
        overlap.grid_origin(Affine(5.0, 0.1, 1000.0, 0, -10.0, 5000.0), ref)


def test_common_grid_union():
    ta, tb = grid(1000.0, 5000.0), grid(1010.0, 4970.0)  # b: 2 cols east, 3 rows south of a
    common = overlap.common_grid([ta, tb], [(6, 8), (5, 9)])
    assert common.shape == (8, 11)
    assert common.transform == ta
    assert common.origins == ((0, 0), (3, 2))
    # b first: the union starts at the origin of a
    common = overlap.common_grid([tb, ta], [(5, 9), (6, 8)])
    assert common.transform == ta
    assert common.origins == ((3, 2), (0, 0))


def test_paste_intersection_only():
    dst = np.zeros((4, 4))
    overlap.paste(dst, (0, 0), np.ones((3, 3)), (2, 3))  # only a 2 x 1 corner is inside
    assert dst.sum() == 2 and dst[2, 3] == 1 and dst[3, 3] == 1
    overlap.paste(dst, (0, 0), np.ones((2, 2)), (10, 10))  # disjoint: nothing
    assert dst.sum() == 2


def test_bounding_window():
    mask = np.zeros((6, 7), bool)
    mask[2, 3] = mask[4, 5] = True
    assert overlap.bounding_window(mask) == ((2, 3), (3, 3))
    with pytest.raises(ValueError):
        overlap.bounding_window(np.zeros((2, 2), bool))


def test_find_overlap_two_bursts():
    # burst b is 3 rows south and 2 cols east of burst a, the valid areas are the full
    # grids but for a nodata border of 1 pixel
    ta, tb = grid(1000.0, 5000.0), grid(1010.0, 4970.0)
    shape_a, shape_b = (6, 8), (5, 9)
    va, vb = np.ones(shape_a, bool), np.ones(shape_b, bool)
    va[0, :] = va[-1, :] = va[:, 0] = va[:, -1] = False
    vb[0, :] = vb[-1, :] = vb[:, 0] = vb[:, -1] = False
    result = overlap.find_overlap([ta, tb], [va, vb])

    # in the frame of a: valid a rows 1-4, cols 1-6; valid b rows 3+1..3+3, cols 2+1..2+7
    # overlap rows 4, cols 3-6
    assert result.mask.shape == (1, 4) and result.mask.all()
    assert result.grid.transform == grid(1000.0 + 5 * 3, 5000.0 - 10 * 4)
    assert result.grid.origins == ((-4, -3), (-1, -1))
    assert result.burst_masks[0].sum() == 4 and result.burst_masks[1].sum() == 4
    assert result.burst_masks[0][4, 3:7].all()
    assert result.burst_masks[1][1, 1:5].all()

    # image[mask] = burst_image[burst_mask]: the same ground pixels
    xa = np.arange(np.prod(shape_a)).reshape(shape_a)
    xb = np.arange(np.prod(shape_b)).reshape(shape_b)
    # the value of the pixel of a at (row, col) of the frame, and of b at (row - 3, col - 2)
    got_a, got_b = xa[result.burst_masks[0]], xb[result.burst_masks[1]]
    assert (got_a == xa[4, 3:7]).all() and (got_b == xb[1, 1:5]).all()


def test_find_overlap_no_overlap():
    ta, tb = grid(1000.0, 5000.0), grid(1000.0, 4000.0)
    with pytest.raises(ValueError, match="no True"):
        overlap.find_overlap([ta, tb], [np.ones((5, 5), bool), np.ones((5, 5), bool)])
