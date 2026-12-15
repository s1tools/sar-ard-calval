"""Tests of the azimuth offsets from the LOS of the static layers (synthetic)."""

import numpy as np
import pytest
from affine import Affine

from phase_discontinuities import azimuth

# LOS of a descending, right-looking track (the sensor is east and slightly south of the target)
LOS_E, LOS_N = 0.55, -0.10


def test_azimuth_direction_of_a_descending_track():
    a_e, a_n = azimuth.azimuth_directions(np.array([LOS_E]), np.array([LOS_N]), "Descending", "Right")
    assert a_e[0] < 0 and a_n[0] < 0  # flight towards the south-west
    assert np.hypot(a_e[0], a_n[0]) == pytest.approx(1)
    # orthogonal to the horizontal LOS
    g = np.array([LOS_E, LOS_N]) / np.hypot(LOS_E, LOS_N)
    assert a_e[0] * g[0] + a_n[0] * g[1] == pytest.approx(0, abs=1e-7)
    # the sensor looks to the right of the flight direction: a x (-g) points down (clockwise)
    look = -g
    assert a_e[0] * look[1] - a_n[0] * look[0] < 0


def test_azimuth_direction_does_not_depend_on_the_los_norm():
    a1 = azimuth.azimuth_directions(np.array([LOS_E]), np.array([LOS_N]), "Descending", "Right")
    a2 = azimuth.azimuth_directions(np.array([3 * LOS_E]), np.array([3 * LOS_N]), "Descending", "Right")
    np.testing.assert_allclose(a1, a2)


def test_azimuth_direction_ascending_track_goes_north_east():
    # ascending right-looking: the sensor is west and slightly north of the target
    a_e, a_n = azimuth.azimuth_directions(np.array([-0.55]), np.array([0.10]), "Ascending", "Right")
    assert a_e[0] > 0 and a_n[0] > 0


def test_nan_is_kept_and_ignored_in_the_mean():
    los_e = np.array([[LOS_E, np.nan], [LOS_E, LOS_E]])
    los_n = np.array([[LOS_N, np.nan], [LOS_N, LOS_N]])
    a_e, a_n = azimuth.azimuth_directions(los_e, los_n, "descending", "right")
    assert np.isnan(a_e[0, 1]) and np.isnan(a_n[0, 1])
    mean = azimuth.mean_azimuth_direction(a_e, a_n)
    assert np.linalg.norm(mean) == pytest.approx(1)
    np.testing.assert_allclose(mean, [a_e[0, 0], a_n[0, 0]], atol=1e-6)


def test_pixel_offsets_to_meters_uses_the_signed_pixel_sizes():
    transform = Affine(5.0, 0, 500000.0, 0, -10.0, 4000000.0)
    east, north = azimuth.pixel_offsets_to_meters([1, 0, 0.1], [0, 1, 0.2], transform)
    np.testing.assert_allclose(east, [5, 0, 0.5])
    np.testing.assert_allclose(north, [0, -10, -2])  # a positive dy (down) is a southward offset
    with pytest.raises(ValueError, match="aligned"):
        azimuth.pixel_offsets_to_meters(1, 1, Affine(5.0, 1.0, 0, 0, -10.0, 0))


def test_projection_on_the_azimuth_direction():
    a_e, a_n = azimuth.azimuth_directions(np.array([LOS_E]), np.array([LOS_N]), "Descending", "Right")
    a = np.array([a_e[0], a_n[0]])
    # an offset along the flight direction is projected on itself, one along the LOS gives 0
    assert azimuth.project(2 * a[0], 2 * a[1], a) == pytest.approx(2)
    g = np.array([LOS_E, LOS_N]) / np.hypot(LOS_E, LOS_N)
    assert azimuth.project(0.3 * g[0], 0.3 * g[1], a) == pytest.approx(0, abs=1e-7)
    # an offset to the south-south-west (the flight direction) is positive, to the north negative
    assert azimuth.project(0, -1.0, a) > 0
    assert azimuth.project(0, 1.0, a) < 0


def test_left_looking_inverts_the_azimuth_direction():
    # a left-looking sensor on a descending track sees the scene from the west
    right = azimuth.azimuth_directions(np.array([-LOS_E]), np.array([LOS_N]), "Ascending", "Right")
    left = azimuth.azimuth_directions(np.array([-LOS_E]), np.array([LOS_N]), "Descending", "Left")
    np.testing.assert_allclose(left, [-right[0], -right[1]])
    assert left[1][0] < 0  # towards the south, as on a descending track


def test_azimuth_direction_checks_the_north_component_with_the_orbit():
    # the LOS of a descending right-looking track, declared as ascending or as left-looking
    with pytest.raises(ValueError, match="not consistent with a ascending orbit"):
        azimuth.azimuth_directions(np.array([LOS_E]), np.array([LOS_N]), "Ascending", "Right")
    with pytest.raises(ValueError, match="not consistent with a descending orbit"):
        azimuth.azimuth_directions(np.array([LOS_E]), np.array([LOS_N]), "Descending", "Left")
    # one pixel with the wrong sign is enough
    with pytest.raises(ValueError):
        azimuth.azimuth_directions(
            np.array([LOS_E, -LOS_E]), np.array([LOS_N, LOS_N]), "Descending", "Right"
        )


def test_unknown_directions_raise():
    with pytest.raises(ValueError, match="Unknown"):
        azimuth.azimuth_directions(np.array([LOS_E]), np.array([LOS_N]), "Descending", "Up")


def test_no_valid_pixel_raises():
    nan = np.full((2, 2), np.nan)
    with pytest.raises(ValueError, match="no valid pixel"):
        azimuth.azimuth_directions(nan, nan, "Descending", "Right")
    with pytest.raises(ValueError, match="No valid"):
        azimuth.mean_azimuth_direction(nan, nan)
