"""
Offsets of the pairs in the azimuth direction, in meters, from the line-of-sight (LOS) unit
vector of the OPERA CSLC-S1-STATIC layers (los_east, los_north: east and north components of
the unit vector from the target to the sensor), using the mean azimuth direction of the burst.

With g the horizontal LOS unit vector (ground to sensor) in the (east, north) frame, the
flight (azimuth) direction of a right-looking sensor is a = (g_N, -g_E): it is orthogonal to
g, and the sensor looks to the right of a (as in the ALE study,
claude-explore-calval-CSLC/single_date/ale_rotated_chip.py). For a left-looking sensor the
sign is inverted. The sign is checked with the orbit pass direction: the flight direction has
a negative north component on a descending track (south-west for S-1) and a positive one on
an ascending track.

The offsets of the pairs are in pixels of the product grid, with x towards the columns (east)
and y towards the rows (down, so south for a north-up grid): the offset in meters is
(dx * pixel_x, dy * pixel_y) in (east, north), with pixel_y < 0 the signed row spacing.
"""

from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np
from affine import Affine


@dataclass(frozen=True)
class StaticLos:
    """Line-of-sight layers of a CSLC-S1-STATIC product and the geometry of the acquisition."""

    los_east: np.ndarray  # float32, NaN outside of the burst
    los_north: np.ndarray
    transform: Affine  # of the grid of the layers
    orbit_pass_direction: str  # "Ascending" or "Descending"
    look_direction: str  # "Left" or "Right"


def read_static_los(static_path) -> StaticLos:
    """
    Read los_east, los_north, the transform of their grid, and the orbit pass direction and
    look direction (group identification) of a CSLC-S1-STATIC product (.h5) with h5py. The
    transform is built from the coordinates of the pixel centers (x_coordinates, y_coordinates)
    and the spacings (x_spacing, y_spacing < 0 for a north-up grid) of the product.
    """
    with h5py.File(static_path, "r") as f:
        data = f["data"]
        los_east, los_north = data["los_east"][()], data["los_north"][()]
        x_spacing, y_spacing = float(data["x_spacing"][()]), float(data["y_spacing"][()])
        x0, y0 = float(data["x_coordinates"][0]), float(data["y_coordinates"][0])
        identification = f["identification"]
        pass_direction, look_direction = (
            _as_str(identification[name][()]) for name in ("orbit_pass_direction", "look_direction")
        )
    transform = Affine(x_spacing, 0.0, x0 - x_spacing / 2, 0.0, y_spacing, y0 - y_spacing / 2)
    return StaticLos(los_east, los_north, transform, pass_direction, look_direction)


def _as_str(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def azimuth_directions(
    los_east, los_north, orbit_pass_direction: str, look_direction: str
) -> tuple[np.ndarray, np.ndarray]:
    """
    Azimuth (flight) direction of each pixel, with g = (los_east, los_north) normalized to
    the horizontal unit vector: a = (g_N, -g_E) for a right-looking sensor, the opposite for
    a left-looking sensor. Returns (a_east, a_north), same shape (NaN where the LOS is NaN).
    The north component must have the sign of the flight direction: negative on a descending
    track, positive on an ascending one (ValueError otherwise).
    """
    look = look_direction.strip().lower()
    orbit = orbit_pass_direction.strip().lower()
    if look not in ("left", "right") or orbit not in ("ascending", "descending"):
        raise ValueError(f"Unknown look direction {look_direction!r} or orbit {orbit_pass_direction!r}")

    norm = np.hypot(los_east, los_north)
    a_east, a_north = los_north / norm, -los_east / norm
    if look == "left":
        a_east, a_north = -a_east, -a_north

    valid_north = a_north[np.isfinite(a_north)]
    consistent = (valid_north < 0).all() if orbit == "descending" else (valid_north > 0).all()
    if valid_north.size == 0:
        raise ValueError("The line of sight has no valid pixel")
    if not consistent:
        raise ValueError(
            f"The north component of the azimuth direction is not consistent with a {orbit} orbit "
            f"({look}-looking): range [{valid_north.min():.3f}, {valid_north.max():.3f}]"
        )
    return a_east, a_north


def mean_azimuth_direction(a_east, a_north) -> np.ndarray:
    """Mean azimuth direction of the valid pixels, as a unit vector (east, north)."""
    valid = np.isfinite(a_east) & np.isfinite(a_north)
    if not valid.any():
        raise ValueError("No valid azimuth direction")
    mean = np.array([a_east[valid].mean(dtype=np.float64), a_north[valid].mean(dtype=np.float64)])
    return mean / np.linalg.norm(mean)


def pixel_offsets_to_meters(dx, dy, transform: Affine) -> tuple[np.ndarray, np.ndarray]:
    """
    Offsets in pixels (dx towards the columns, dy towards the rows) to meters (east, north):
    the pixel sizes are the ones of the transform (transform.e < 0 for a north-up grid).
    """
    if transform.b != 0 or transform.d != 0:
        raise ValueError("The grid must be aligned with east and north")
    return np.asarray(dx) * transform.a, np.asarray(dy) * transform.e


def project(east, north, direction) -> np.ndarray:
    """Component of the offsets (east, north) along the unit vector direction (east, north)."""
    return np.asarray(east) * direction[0] + np.asarray(north) * direction[1]
