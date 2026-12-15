"""
Implement layover shadow foreslope backslope computation
Inspired by spherical formulas in [1]. Framework initially set in [2].
    [1] C. Olmsted, “Alaska SAR Facility Scientific SAR User’s Guide,” 1993, Appendix D.
    [2] W. G. Kropatsch and D. Strobl, “The Generation of SAR Layover and Shadow Maps From Digital Elevation Models,” IEEE Transactions on Geoscience and Remote Sensing, vol. 28, no. 1, pp. 98–107, 1990, doi: 10.1109/36.45752.
"""

import datetime
from abc import ABC, abstractmethod
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from itertools import product
from typing import Any, Optional, TypeVar

import numpy as np
import pyproj
import rasterio
import rasterio.windows
from affine import Affine
from matplotlib import pyplot as plt
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.transform import xy
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
from tqdm import tqdm

T = TypeVar("T", float, NDArray)


class GeocodingBackend(ABC):
    """
    Geocoding backend from the orbit
    """

    @abstractmethod
    def Zero_Doppler_sat_positions_inverse_geocoding(self, points: NDArray) -> NDArray:
        """
        Simplified interface to inverse geocoding function.
        Takes 3D points and returns satellite zero-Doppler positions.
        Initial guess of azimuth times is done from the orbit file.
        """
        ...


try:
    from eos.products.sentinel1.orbit_catalog import (
        parse_statevectors,  # Parse statevectors
    )
    from eos.sar.orbit import (
        Orbit,  # Construct StateVectors interpolator for position and velocity
    )
    from eos.sar.range_doppler import (
        iterative_projection,  # backward geocoding assuming Zero Doppler
    )

    class S1EosSarGeocodingBackend(GeocodingBackend):
        """
        Use EOS-SAR. Only for Sentinel-1 Orbit files.
        """

        def __init__(
            self,
            orbit_path: str,
            start_iso_date: str,
            end_iso_date: str,
            buffer_seconds: float,
            orbit_degree: int = 7,
        ):

            # Parse a Sentinel-1 orbit file between start and end date of state vector times, and store in the object.
            buffer = datetime.timedelta(seconds=buffer_seconds)
            start = datetime.datetime.fromisoformat(start_iso_date) - buffer
            end = datetime.datetime.fromisoformat(end_iso_date) + buffer

            with open(orbit_path, "rb") as f:
                xml_content = f.read()

            statevectors = parse_statevectors(xml_content, start, end)

            self.orbit = Orbit(statevectors, degree=orbit_degree)

        def Zero_Doppler_sat_positions_inverse_geocoding(
            self, points: NDArray
        ) -> NDArray:
            """
            Simplified interface to inverse geocoding function.
            Takes 3D points and returns satellite zero-Doppler positions.
            Initial guess of azimuth times is done from the orbit file.
            """

            # For each DEM point (ECEF) find Zero Doppler azimuth time
            azt_sensing, _, _ = iterative_projection(
                self.orbit, points[:, 0], points[:, 1], points[:, 2]
            )
            # deduce sat position (ECEF)
            sat = self.orbit.evaluate(azt_sensing)

            return sat

except ModuleNotFoundError:
    pass

try:
    from eo_products.sentinel1.reader import read_external_orbit
    from perseo_core.geometry.geocoding.inverse import inverse_geocoding_monostatic
    from perseo_core.timing import PreciseDateTime

    class S1EOProductsPerseoGeocodingBackend(GeocodingBackend):
        """
        Use EO Products and Perseo CORE. Only for Sentinel1 orbit files.
        """

        def __init__(
            self,
            orbit_path: str,
            start_iso_date: str,
            end_iso_date: str,
            buffer_seconds: float,
        ):

            # Parse a Sentinel-1 orbit file between start and end date of state vector times, and store in the object.
            state_vectors = read_external_orbit(
                orbit_path,
                (
                    PreciseDateTime.fromisoformat(start_iso_date) - buffer_seconds,
                    PreciseDateTime.fromisoformat(end_iso_date) + buffer_seconds,
                ),
            )
            self.orbit = state_vectors.orbit

        def Zero_Doppler_sat_positions_inverse_geocoding(
            self, points: NDArray
        ) -> NDArray:
            """
            Simplified interface to inverse geocoding function.
            Takes 3D points and returns satellite zero-Doppler positions.
            Initial guess of azimuth times is done from the orbit file.
            """
            start, stop = self.orbit.domain
            middle_time = start + (stop - start) / 2
            azimuth_times, range_times = inverse_geocoding_monostatic(
                trajectory=self.orbit,
                ground_points=points,
                doppler_frequencies=0.0,
                wavelength=1,  # no effect when zero doppler
                az_initial_time_guesses=middle_time,
            )
            sat = self.orbit.position(azimuth_times)
            return sat

except ModuleNotFoundError:
    pass


class GEOBACKENDS(Enum):
    EOS_SAR = 0
    EO_PRODUCTS_PERSEO = 1


def raster_xy_grid(
    raster_shape: tuple[int, int], transform: Affine
) -> tuple[NDArray, NDArray]:
    """
    Get the x, y (geographic coordinates, for instance longitude and latitude) grid of the raster.

    Parameters
    ----------
    raster_shape : tuple[int, int]
        (h, w).
    transform : Affine
        Raster transform.

    Returns
    -------
    x : NDArray (h, w)
        x coordinate for each raster point.
    y : NDArray (h, w)
        y coordinate for each raster point.

    """
    # get dem points in crs
    col, row = np.meshgrid(np.arange(raster_shape[1]), np.arange(raster_shape[0]))
    col = col.ravel()
    row = row.ravel()

    # get the center geographic coords
    x, y = xy(transform, row, col, offset="center")

    # reshape
    x = x.reshape(raster_shape)
    y = y.reshape(raster_shape)

    return x, y


def get_slope_x_y_zevenbergen_thorne(
    array: NDArray, res_x: float, res_y: float
) -> tuple[NDArray, NDArray]:
    """
    Compute slope of raster using the centered gradient formula of zevenbergen_thorne,
    which is basically slope_along_rows = array[i + 1, j] - array[i - 1, j] / (2 * resolution_rows)

    For arrays such as dems, usually res_x > 0 and res_y < 0.
    Note that the first/last column/line will be NaN.

    Parameters
    ----------
    array : NDArray (H, W)
       we suppose that the array is in a projected coordinate system (x, y),
       where x is associated to columns and y to rows.
       For instance, x is east and y is north.
    res_x : float
        resolution along x (columns), usually in meters, usually res_x > 0.
    res_y : float
        resolution along y (rows), usually in meters, usually res_y < 0.

    Returns
    -------
    slope_x : NDArray (H, W)
        Slope along x in units of array per unit of resolution.
    slope_y : NDArray (H, W)
        Slope along x in units of array per unit of resolution.

    Notes
    -----
    The unit of the slopes:
        here is an example: Suppose the array is a DEM in meters, and the resolution is in meters
        the slopes will be in meters/meters. In this case, they can also be thought of as the tangent
        of the slope angle.
    """
    # along rows
    slope_y = np.pad(array[2:, :] - array[:-2, :], {0: 1}, constant_values=np.nan) / (
        2 * res_y
    )
    # along cols
    slope_x = np.pad(array[:, 2:] - array[:, :-2], {1: 1}, constant_values=np.nan) / (
        2 * res_x
    )

    return slope_x, slope_y


def compute_derivatives_analytic(
    sat: NDArray, points_3D: NDArray, Re: float, dh_dr: NDArray
) -> tuple[NDArray, NDArray]:
    """
    Compute the derivative dR_dr and dtheta_dr used to detect active layover and active shadow using the Olmsted [1] appendix approach.

    Parameters
    ----------
    sat : (..., 3), for instance (H, W, 3) or (N,3)
        SAT ECEF coords.
    points_3D : (..., 3), for instance (H, W, 3) or (N,3)
        DEM 3D points in ECEF.
    Re : float
        Earth radius estimated locally.
    dh_dr : (H, W) or (N,)
        DEM slope in the Look Direction.

    Returns
    -------
    dR_dr : Same dimensions as input with the last axis removed, for instance (H, W) or (N,)
        Range derivative in look direction.
    dtheta_dr : Same dimensions as input with the last axis removed, for instance (H, W) or (N,)
        look angle derivative in look direction.

    Notes
    -----
    [1] C. Olmsted, “Alaska SAR Facility Scientific SAR User’s Guide,” 1993, Appendix D.

    """
    assert sat.shape[:-1] == points_3D.shape[:-1] == dh_dr.shape

    R = np.linalg.norm(sat - points_3D, axis=-1)
    Re_plus_H = np.linalg.norm(sat, axis=-1)
    Re_plus_h = np.linalg.norm(points_3D, axis=-1)

    # theta is the SAR look angle
    cos_theta = (Re_plus_H**2 + R**2 - Re_plus_h**2) / (2 * Re_plus_H * R)
    sin_theta = np.sqrt(1 - cos_theta**2)

    # rho is the angle between the lines joining the center of the earth to the satellite and target
    cos_rho = (Re_plus_H**2 + Re_plus_h**2 - R**2) / (2 * Re_plus_H * Re_plus_h)
    sin_rho = np.sqrt(1 - cos_rho**2)

    # Olmsted [1] wrote the formula for RdR/dr. We just divide by R here.
    dR_dr = (Re_plus_h - Re_plus_H * cos_rho) / R * dh_dr + (
        Re_plus_H * Re_plus_h
    ) / Re / R * sin_rho

    # Olmsted [1] wrote the formula for dphi/dr, we derived the formula for dtheta/dr instead
    # because it is usually used instead (see Kropatsch [2])
    num = Re_plus_h * dh_dr + dR_dr * (Re_plus_H * cos_theta - R)
    denum = Re_plus_H * sin_theta * R
    dtheta_dr = num / denum

    return dR_dr, dtheta_dr


def compute_R_theta(points_3D: NDArray, sat: NDArray) -> tuple[NDArray, NDArray]:
    """
    Compute range and look angle from 3D points and associated satellite positions.
    Instead of using the cosine rule (as shown in compute_derivatives_analytic),
    we use the scalar product. Both should yield the same result.

    Parameters
    ----------
    points_3D : (..., 3), for instance (H, W, 3) or (N,3)
        3D points.
    sat : (..., 3), for instance (H, W, 3) or (N,3)
        satellite positions.

    Returns
    -------
    R : (...), for instance (H, W) or (N,)
        Range.
    theta : (...), for instance (H, W) or (N,)
        Look angle.
    """
    los = points_3D - sat
    R = np.linalg.norm(los, axis=-1)

    # highly unlikely to have division by zero
    los /= R[..., None]

    # highly unlikely to have division by zero
    sat_down = -sat / np.linalg.norm(sat, axis=-1)[..., None]
    theta = np.acos(np.sum(los * sat_down, axis=-1))
    return R, theta


def compute_inc_angle(sat: NDArray, points_3D: NDArray) -> NDArray:
    """
    Compute incidence angle knowing satellite position and 3D point position.
    The normal is the geocentric normal, i.e. the radial line passing through the center of the Earth,
    not geodetic which would be the normal to reference ellipsoid). This is done for simplicity.

    Parameters
    ----------
    sat : (..., 3), for instance (H, W, 3) or (N,3)
        satellite positions in ECEF.
    points_3D : (..., 3), for instance (H, W, 3) or (N,3)
        3D points in ECEF.
    Returns
    -------
    phi : (...), for instance (H, W) or (N,)
        Incidence angle, computed with geocentric normal.
    """
    los = normalize(sat - points_3D)

    normal = normalize(points_3D)

    phi = np.acos(np.sum(los * normal, axis=-1))

    return phi


def compute_sat_points_3D(
    dem: NDArray,
    dem_transform: Affine,
    dem_crs: CRS,
    geocoding_backend: GeocodingBackend,
) -> tuple[NDArray, NDArray]:
    """
    Starting from a DEM and an orbit interpolator (inside s1_geocoding_backend), determine the Zero Doppler azimuth time of each 3D point by
    solving the Doppler equation. Returns the corresponding satellite position to each 3D point in ECEF coordinates.

    Parameters
    ----------
    dem : NDArray (H, W)
        DEM, preferably in ellipsoidal height. Otherwise, make sure the geoid layer is available for pyproj since the function will attempt to convert the points to ECEF (epsg: 4978).
    dem_transform : Affine
        Transform from pixel coordinates to coordinates in DEM CRS. Transform follows pixel is area convention.
    dem_crs : CRS
        CRS of the DEM. If 3D CRS, ensure pyproj has the geoid layer.
    geocoding_backend: GeocodingBackend
        Geocoding backend to find zero doppler position of satellite for a 3D point.

    Returns
    -------
    sat : NDArray (H, W, 3)
        satellite positions in ECEF.
    points_3D : NDArray (H, W, 3)
        3D points in ECEF.
    """
    ecef_crs = pyproj.crs.CRS.from_epsg(4978)
    dem_to_ecef = pyproj.Transformer.from_crs(dem_crs, ecef_crs, always_xy=True)

    # geo coords of dem
    x, y = raster_xy_grid(dem.shape, dem_transform)

    # dem in ECEF
    gx, gy, gz = dem_to_ecef.transform(x, y, dem)
    points_3D = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1)

    # For each DEM point (ECEF) find Zero Doppler azimuth time
    sat = geocoding_backend.Zero_Doppler_sat_positions_inverse_geocoding(points_3D)

    sat = sat.reshape(*dem.shape, 3)
    points_3D = points_3D.reshape(*dem.shape, 3)

    return sat, points_3D


def compute_look_dir_dem_crs(
    sat: NDArray,
    points_3D: NDArray,
    dem: NDArray,
    dem_transform: Affine,
    dem_crs: CRS,
) -> NDArray:
    """
    Compute the SAR look direction expressed in the DEM coordinate system.

    The line-of-sight vector is first computed in ECEF coordinates and a
    virtual point located one meter away is projected into the DEM CRS.
    The resulting horizontal direction is converted into a normalized look
    direction from the satellite toward the ground.

    Parameters
    ----------
    sat : NDArray (H, W, 3)
        Satellite positions in ECEF coordinates.
    points_3D : NDArray (H, W, 3)
        Ground points in ECEF coordinates.
    dem : NDArray (H, W)
        DEM used to define the vertical component in the DEM CRS.
    dem_transform : Affine
        DEM georeferencing transform.
    dem_crs : CRS
        DEM coordinate reference system.

    Returns
    -------
    NDArray (H, W, 2)
        Normalized horizontal look direction in the DEM CRS.
    """

    los_geo = sat - points_3D
    los_geo = normalize(los_geo)

    # define a 3D point at 1 meter along los
    virtual_point = points_3D + los_geo

    # Then convert to dem crs
    ecef_crs = pyproj.crs.CRS.from_epsg(4978)
    ecef_to_dem = pyproj.Transformer.from_crs(ecef_crs, dem_crs, always_xy=True)

    dem_shape = dem.shape
    # geo coords of dem
    x, y = raster_xy_grid(dem_shape, dem_transform)
    x_virt, y_virt, h_virt = ecef_to_dem.transform(
        virtual_point[..., 0],
        virtual_point[..., 1],
        virtual_point[..., 2]
    )

    los_dem = np.stack((x_virt - x, y_virt - y, h_virt - dem), axis=-1)
    los_dem = normalize(los_dem)

    # sat to point, invert the sign
    look_dir = -los_dem[..., :2]
    look_dir = normalize(look_dir)

    return look_dir


def normalize(array: NDArray) -> NDArray:
    """
    Normalize vectors along the last axis.

    Parameters
    ----------
    array : NDArray
        Array of vectors. The last dimension is interpreted as the
        vector dimension.

    Returns
    -------
    NDArray
        Input array normalized to unit norm along the last axis.
        Vectors with zero norm are left unchanged.
    """
    norm = np.linalg.norm(array, axis=-1)
    norm[norm == 0] = 1
    return array / norm[..., None]


def assert_crs_is_utm(crs: CRS) -> None:
    """
    Assert that a CRS is a UTM coordinate reference system.

    Parameters
    ----------
    crs : CRS
        Coordinate reference system to validate.
    """
    assert "UTM" in crs.to_wkt()


def check_transform(transform: Affine) -> tuple[float, float]:
    """
    Validate that a transform is axis-aligned and return its resolutions.

    Parameters
    ----------
    transform : Affine
        Raster affine transform.

    Returns
    -------
    res_x : float
        Resolution along the x axis.
    res_y : float
        Resolution along the y axis.
    """
    # not rotated in CRS, aligned with CRS grid
    assert transform.b == 0
    assert transform.d == 0

    # Then the resolution in x, y of the projected CRS is simply shown below
    res_x = transform.a
    res_y = transform.e

    return res_x, res_y


def check_dem_get_res(
    dem_transform: Affine,
    dem_crs: CRS,
) -> tuple[float, float]:
    """
    Validate DEM geometry and return DEM resolutions.

    Parameters
    ----------
    dem_transform : Affine
        DEM affine transform.
    dem_crs : CRS
        DEM coordinate reference system.

    Returns
    -------
    res_x : float
        Resolution along the x axis.
    res_y : float
        Resolution along the y axis.
    """
    assert_crs_is_utm(dem_crs)
    return check_transform(dem_transform)


def compute_slope(
    array: NDArray, res_x: float, res_y: float, look_dir: NDArray
) -> NDArray:
    """
    Compute slope along look direction.

    Parameters
    ----------
    array : NDArray (H, W)
        Array for which to compute slope.
    res_x : float
        resolution along x (columns).
    res_y : float
        resolution along y (rows).
    look_dir : NDArray (H, W, 2)
        Normalized horizontal look direction.

    Returns
    -------
    slope: NDArray (H, W)
        Slope projected along look direction.
        It will be in the units of the array and the resolution (which depends on the CRS).
        For instance, if array is in meters and the resolution is in meters, the slope will be in meters/meters.
    """
    # compute slope
    slope_x, slope_y = get_slope_x_y_zevenbergen_thorne(array, res_x, res_y)
    slope = slope_x * look_dir[..., 0] + slope_y * look_dir[..., 1]
    return slope


def slope_classif(
    dh_dr: NDArray, epsilon_slope: float = 5e-2
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    """
    Classify array elements as foreslope, backslope, or flat.

    Parameters
    ----------
    dh_dr : NDArray, any shape but typically (H, W)
        Slope of DEM along the look direction. It is in units of vertical height per horizontal distance.
    epsilon_slope : float, optional
        Threshold to classify into different slope classes.
        It is in units of vertical height per horizontal distance.
        If both dimensions have the same units, for instance meters/meters,
        then epsilon_slope is interpreted as a slope percentage
        below which array elements are classified as flat. The default is 5e-2 (5 percent slope).

    Returns
    -------
    foreslope : NDArray[np.bool_]
        foreslope mask.
    backslope : NDArray[np.bool_]
        backslope mask.
    flat : NDArray[np.bool_]
        flat mask.

    Notes
    -----
    No special treatment is done for NaNs.
    NaNs in the input should appear as False in the 3 masks.
    """
    # slope greater than epsilon
    foreslope = dh_dr > epsilon_slope
    backslope = dh_dr < -epsilon_slope
    flat = (dh_dr <= epsilon_slope) & (dh_dr >= -epsilon_slope)
    return foreslope, backslope, flat


def derivatives_analytic(
    sat: NDArray,
    points_3D: NDArray,
    dem_transform: Affine,
    dem_crs: CRS,
    look_dir: NDArray,
) -> tuple[NDArray, NDArray]:
    """
    Computes the derivatives dR/dr (slant range against ground range) and dtheta/dr (look angle against ground range).
    Uses Olmsted [1] formulas. This implementation should provide a good approximation.


    Parameters
    ----------
    sat : NDArray (H, W, 3)
        Satellite ECEF positions.
    points_3D : NDArray (H, W, 3)
        DEM 3D ECEF positions.
    dem_transform : Affine
        Dem transform from image coordinates to DEM CRS.
    dem_crs : CRS
        DEM CRS corresponding to the transform.
    look_dir : NDArray (H, W, 2)
        Normalized horizontal look direction..

    Returns
    -------
    dR_dr: NDArray (H, W)
        derivative of slant range against ground range.
    dtheta_dr:  NDArray (H, W)
        derivative of look angle against ground range.
    """
    ecef_crs = pyproj.crs.CRS.from_epsg(4978)
    dem_to_ecef = pyproj.Transformer.from_crs(dem_crs, ecef_crs, always_xy=True)

    dem_shape = points_3D.shape[:2]
    # Compute earth Radius at middle of scene, you could convert to llh instead and use formula
    mr = dem_shape[0] // 2
    mc = dem_shape[1] // 2
    mx, my = dem_transform * (mc + 0.5, mr + 0.5)
    pt = np.stack(dem_to_ecef.transform(mx, my, 0), axis=-1)
    Re = np.linalg.norm(pt)

    # compute geocentric height with spherical model
    dem = np.linalg.norm(points_3D, axis=2) - Re

    res_x, res_y = check_dem_get_res(dem_transform, dem_crs)
    dh_dr = compute_slope(dem, res_x, res_y, look_dir)

    dR_dr, dtheta_dr = compute_derivatives_analytic(sat, points_3D, Re, dh_dr)

    return dR_dr, dtheta_dr


def active_layover_shadow_classif(
    dR_dr: NDArray, dtheta_dr: NDArray
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """
    Find active layover and shadow areas as elements where the input is strictly negative.

    Parameters
    ----------
    dR_dr: NDArray (H, W)
        derivative of slant range against ground range.
    dtheta_dr:  NDArray (H, W)
        derivative of look angle against ground range.

    Returns
    -------
    active_layover : NDArray[np.bool_] (H, W)
        Active layover mask.
    active_shadow : NDArray[np.bool_]
        Active shadow mask.
    """
    active_layover = dR_dr < 0
    active_shadow = dtheta_dr < 0
    return active_layover, active_shadow


def active_layover_shadow_classif_incidence_vs_slope(
    phi: NDArray, dh_dr: NDArray
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """
    Classify active layover and shadow areas using the incidence angle and the slope in the look direction.

    Parameters
    ----------
    phi : NDArray
        incidence angle.
    dh_dr : NDArray
        DEM slope in look direction
        both dh and dr should have the same units,in meters/meters for instance, to interpret the slope as tan(slope_angle).

    Returns
    -------
    active_layover : NDArray[np.bool_] (H, W)
        Active layover mask.
    active_shadow : NDArray[np.bool_]
        Active shadow mask.
    """

    slope_rad = np.atan(dh_dr)
    active_layover = slope_rad > phi
    active_shadow = slope_rad < phi - np.pi / 2
    return active_layover, active_shadow


def rasterize_segment(i0: float, j0: float, i1: float, j1: float):
    """
    Get the integer pixel positions that intersect a segment formed between two floating pixel points.

    Parameters
    ----------
    i0 : float
        row of pixel 0.
    j0 : float
        col of pixel 0.
    i1 : float
        row of pixel 1.
    j1 : float
        col of pixel 1.

    Returns
    -------
    NDArray (N, 2)
        Array of integer pixels in the format (row, col).
    """

    length = np.hypot(i1 - i0, j1 - j0)
    n = max(2, int(np.ceil(length)))

    t = np.linspace(0, 1, n)

    ii = np.round(i0 + t * (i1 - i0)).astype(int)
    jj = np.round(j0 + t * (j1 - j0)).astype(int)

    return np.unique(np.column_stack((ii, jj)), axis=0)


def sample_id_to_ij(
    sample_id: T,
    x: float,
    y: float,
    eps: float,
    l: tuple[float, float],
    grid_transform: Affine,
    inverse_direction: bool,
) -> tuple[T, T]:
    """
    Starting from an x, y geographic position, and moving along the look direction with an epsilon step,
    convert a sample id (number of steps) to its corresponding pixel position in the image.

    Parameters
    ----------
    sample_id : float
        Step number along line of sight.
    x : float
        x coordinate in a crs.
    y : float
        y coordinate in a crs.
    eps : float
        epsilon step in a crs .
    l : tuple[float, float]
        Horizontal look direction in a crs.
    grid_transform : Affine
        Transform from pixel coordinates to coords in the CRS.
    inverse_direction : bool
        Whether to take steps in the inverse look direction.

    Returns
    -------
    i: float
        row coordinate.
    j: float
        column coordinate.
    """

    "inverse_direction: go to near range (inverse of look dir), otherwise go to far range"

    mult = -1 if inverse_direction else 1
    x_samp, y_samp = (
        x + sample_id * mult * eps * l[0],
        y + sample_id * mult * eps * l[1],
    )
    j_samp, i_samp = ~grid_transform * (x_samp, y_samp)
    j_samp -= 0.5
    i_samp -= 0.5
    return i_samp, j_samp


def func_at_sample_id(
    sample_id: float,
    func_interpolator: RegularGridInterpolator,
    x: float,
    y: float,
    eps: float,
    l: tuple[float, float],
    grid_transform: Affine,
    inverse_direction: bool,
) -> float:
    """
    Evaluate a function at a sample id taken with eps step along look direction.

    Parameters
    ----------
    sample_id : float
        Step number along line of sight.
    func_interpolator : RegularGridInterpolator
        Interpolator of a function from its pixel coordinates.
    x : float
        x coordinate in a crs.
    y : float
        y coordinate in a crs.
    eps : float
        epsilon step in a crs .
    l : tuple[float, float]
        Horizontal look direction in a crs.
    grid_transform : Affine
        Transform from pixel coordinates to coords in the CRS.
    inverse_direction : bool
        Whether to take steps in the inverse look direction.

    Returns
    -------
    float
        Evaluated function.
    """
    i_samp, j_samp = sample_id_to_ij(
        sample_id, x, y, eps, l, grid_transform, inverse_direction
    )
    func_samp = func_interpolator((i_samp, j_samp))
    assert func_samp.size == 1

    return float(func_samp)


def search_for_root(
    func_interpolator: RegularGridInterpolator,
    x: float,
    y: float,
    eps: float,
    l: tuple[float, float],
    grid_transform: Affine,
    inverse_direction: bool,
    func0: Optional[float] = None,
) -> tuple[float, float, float]:
    """
    Search along the look direction for the root of a function.
    The functions handled here are special in the sense that they are usually
    positive almost everywhere but are negative on some singularities (given by x, y).
    Therefore, the code starts by a linear search from the singularities to find a bracketing interval.
    Then, Brent's root finding method is used.

    Parameters
    ----------
    func_interpolator : RegularGridInterpolator
        Interpolator of a function from its pixel coordinates.
    x : float
        x coordinate in a crs.
    y : float
        y coordinate in a crs.
    eps : float
        epsilon step in a crs.
    l : tuple[float, float]
        Horizontal look direction in a crs.
    grid_transform : Affine
        Transform from pixel coordinates to coords in the CRS.
    inverse_direction : bool
        Whether to take steps in the inverse look direction.
    func0 : Optional[float], optional
        Value of function at (x,y).
        If already known, pass the value with this parameter to avoid to recompute it. The default is None.

    Returns
    -------
    sample_id_sol : float
        sample id (eps steps along look direction) at the solution.
    i_sol : float
        row of solution.
    j_sol : float
        col of solution.
    """

    # Do a quick linear search
    sample_id = 1
    if func0 is None:
        func0 = func_at_sample_id(
            0, func_interpolator, x, y, eps, l, grid_transform, inverse_direction
        )
    dR_los = [
        func0,
        func_at_sample_id(
            sample_id,
            func_interpolator,
            x,
            y,
            eps,
            l,
            grid_transform,
            inverse_direction,
        ),
    ]

    while dR_los[-1] < 0:
        sample_id += 1
        dR_los.append(
            func_at_sample_id(
                sample_id,
                func_interpolator,
                x,
                y,
                eps,
                l,
                grid_transform,
                inverse_direction,
            )
        )

    # bracket
    last_two = dR_los[-2:]
    assert last_two[0] < 0 and last_two[1] > 0
    a, b = len(dR_los) - 2, len(dR_los) - 1

    # # find root
    sample_id_sol, r = brentq(
        func_at_sample_id,
        a,
        b,
        args=(func_interpolator, x, y, eps, l, grid_transform, inverse_direction),
        full_output=True,
        xtol=1e-3,
    )

    i_sol, j_sol = sample_id_to_ij(
        sample_id_sol, x, y, eps, l, grid_transform, inverse_direction=inverse_direction
    )

    return sample_id_sol, i_sol, j_sol


def compute_layover_with_passive(
    dR_dr: NDArray,
    R: NDArray,
    look_dir: NDArray,
    grid_transform: Affine,
    frac_resolution_step: float = 0.1,
    plot: bool = False,
    only_boundary_pixels: bool = False,
) -> NDArray[np.bool_]:
    """
    Compute the layover mask including the active and passive layover.

    Parameters
    ----------
    dR_dr : NDArray (H, W)
        Derivative of slant range as a function of ground range.
    R : NDArray (H, W)
        Slant Range.
    look_dir : NDArray (H, W, 2)
        Horizontal look direction in the CRS.
    grid_transform : Affine
        Transform from the pixel coordinates to the CRS coordinates.
    frac_resolution_step : float, optional
        Step to take in the look direction when searching for roots of derivative or for boundaries of passive layover regions. The default is 0.1.
    plot : bool, optional
        Whether to plot the profile of slant range at each detected pixel. Not recommended, only for debug purposes. The default is False.
    only_boundary_pixels : bool, optional
        Whether to restrict the search of passive regions on boundary pixels of active regions. A non-boundary pixel is surrounded by active layover pixels on all 8 neighbors. The default is False.

    Returns
    -------
    layover_mask: NDArray[np.bool_]
        Mask of active and passive layover regions.

    Raises
    ------
    e
        All exceptions that might occur are not caught,
        except for when the search (active or passive) exceeds raster limits.
        In this specific case, the corresponding pixel is skipped.
    """

    active_layover = dR_dr < 0

    ia, ja = np.nonzero(active_layover)
    layover_mask = active_layover.copy()

    grid_h, grid_w = R.shape
    R_interp = RegularGridInterpolator(
        (np.arange(1, grid_h - 1), np.arange(1, grid_w - 1)),
        R[1:-1, 1:-1],
        method="linear",
    )
    dR_interp = RegularGridInterpolator(
        (np.arange(1, grid_h - 1), np.arange(1, grid_w - 1)),
        dR_dr[1:-1, 1:-1],
        method="linear",
    )

    res_x, res_y = check_transform(grid_transform)
    res = min(abs(res_x), abs(res_y))
    eps = frac_resolution_step * res  # step in los to take, in units of the CRS

    for i, j in zip(ia, ja):
        if only_boundary_pixels and np.all(
            active_layover[i - 1 : i + 2, j - 1 : j + 2]
        ):
            # not a boundary pixel
            continue

        x, y = grid_transform * (j + 0.5, i + 0.5)

        l = look_dir[i, j]
        assert l.shape == (2,)
        l = (l[0], l[1])

        try:
            sample_id_max, i_max, j_max = search_for_root(
                dR_interp,
                x,
                y,
                eps,
                l,
                grid_transform,
                inverse_direction=True,
                func0=dR_dr[i, j],
            )
            R_max = R_interp((i_max, j_max))

            sample_id_min, i_min, j_min = search_for_root(
                dR_interp,
                x,
                y,
                eps,
                l,
                grid_transform,
                inverse_direction=False,
                func0=dR_dr[i, j],
            )
            R_min = R_interp((i_min, j_min))

            if R_max < R_min:
                # TODO fix this
                # When the root of the derivative is not exactly on the optimum, this can happen
                continue

            # then do a linear search starting from min
            sample_id = sample_id_min + 1
            inverse_direction = False
            R_los = func_at_sample_id(
                sample_id,
                R_interp,
                x,
                y,
                eps,
                l,
                grid_transform,
                inverse_direction=inverse_direction,
            )
            while R_los < R_max:
                sample_id += 1
                R_los = func_at_sample_id(
                    sample_id,
                    R_interp,
                    x,
                    y,
                    eps,
                    l,
                    grid_transform,
                    inverse_direction=inverse_direction,
                )

            sample_id_far_passive = sample_id
            i_far, j_far = sample_id_to_ij(
                sample_id_far_passive, x, y, eps, l, grid_transform, inverse_direction
            )

            # then do a linear search starting from max
            sample_id = sample_id_max + 1
            inverse_direction = True
            R_los = func_at_sample_id(
                sample_id,
                R_interp,
                x,
                y,
                eps,
                l,
                grid_transform,
                inverse_direction=inverse_direction,
            )

            while R_los > R_min:
                sample_id += 1
                R_los = func_at_sample_id(
                    sample_id,
                    R_interp,
                    x,
                    y,
                    eps,
                    l,
                    grid_transform,
                    inverse_direction=inverse_direction,
                )

            sample_id_near_passive = sample_id
            i_near, j_near = sample_id_to_ij(
                sample_id_near_passive, x, y, eps, l, grid_transform, inverse_direction
            )

            pixels = rasterize_segment(i_near, j_near, i_far, j_far)
            layover_mask[pixels[:, 0], pixels[:, 1]] = True

            if plot:
                samples = np.arange(
                    -10 - round(sample_id_near_passive),
                    10 + round(sample_id_far_passive),
                )
                profile = R_interp(
                    np.stack(
                        sample_id_to_ij(
                            samples,
                            x,
                            y,
                            eps,
                            l,
                            grid_transform,
                            inverse_direction=False,
                        ),
                        axis=-1,
                    )
                )

                plt.figure()
                plt.plot(profile)
                plt.ylabel("Range")
                plt.xlabel("subpixel sample id")
                plt.hlines(R_max, 0, len(samples), linestyles="dashed", color="red")
                plt.vlines(
                    -sample_id_max - samples[0],
                    min(profile),
                    max(profile),
                    linestyles="dashed",
                    color="red",
                )
                plt.hlines(R_min, 0, len(samples), linestyles="dashed", color="orange")
                plt.vlines(
                    sample_id_min - samples[0],
                    min(profile),
                    max(profile),
                    linestyles="dashed",
                    color="orange",
                )

                plt.vlines(
                    -sample_id_near_passive - samples[0],
                    min(profile),
                    max(profile),
                    linestyles="dashed",
                    color="green",
                )
                plt.vlines(
                    sample_id_far_passive - samples[0],
                    min(profile),
                    max(profile),
                    linestyles="dashed",
                    color="green",
                )

                plt.show()
        except ValueError as e:
            # Went out of bounds of the interpolator in the search
            if "One of the requested xi is out of bounds" in str(e):
                continue
            else:
                raise e

    return layover_mask


def compute_shadow_with_passive(
    dtheta_dr: NDArray,
    theta: NDArray,
    look_dir: NDArray,
    grid_transform: Affine,
    frac_resolution_step: float = 0.1,
    plot: bool = False,
    only_boundary_pixels: bool = False,
) -> NDArray[np.bool_]:
    """
    Compute the shadow mask including the active and passive shadow.

    Parameters
    ----------
    dtheta_dr : NDArray (H, W)
        Derivative of look angle as a function of ground range.
    theta : NDArray (H, W)
        Look angle.
    look_dir : NDArray (H, W, 2)
        Horizontal look direction in the CRS.
    grid_transform : Affine
        Transform from the pixel coordinates to the CRS coordinates.
    frac_resolution_step : float, optional
        Step to take in the look direction when searching for roots of derivative or for boundaries of passive shadow regions. The default is 0.1.
    plot : bool, optional
        Whether to plot the profile of look angle at each detected pixel. Not recommended, only for debug purposes. The default is False.
    only_boundary_pixels : bool, optional
        Whether to restrict the search of passive regions on boundary pixels of active regions. A non-boundary pixel is surrounded by active layover pixels on all 8 neighbors. The default is False.

    Returns
    -------
    shadow_mask: NDArray[np.bool_]
        Mask of active and passive shadow regions.

    Raises
    ------
    e
        All exceptions that might occur are not caught,
        except for when the search (active or passive) exceeds raster limits.
        In this specific case, the corresponding pixel is skipped.
    """
    active_shadow = dtheta_dr < 0

    ia, ja = np.nonzero(active_shadow)
    shadow_mask = active_shadow.copy()

    grid_h, grid_w = theta.shape
    theta_interp = RegularGridInterpolator(
        (np.arange(1, grid_h - 1), np.arange(1, grid_w - 1)),
        theta[1:-1, 1:-1],
        method="linear",
    )
    dtheta_interp = RegularGridInterpolator(
        (np.arange(1, grid_h - 1), np.arange(1, grid_w - 1)),
        dtheta_dr[1:-1, 1:-1],
        method="linear",
    )

    res_x, res_y = check_transform(grid_transform)
    res = min(abs(res_x), abs(res_y))
    eps = frac_resolution_step * res  # step in los to take, in units of the CRS

    for i, j in zip(ia, ja):
        if only_boundary_pixels and np.all(active_shadow[i - 1 : i + 2, j - 1 : j + 2]):
            # not a boundary pixel
            continue

        x, y = grid_transform * (j + 0.5, i + 0.5)

        l = look_dir[i, j]
        assert l.shape == (2,)
        l = (l[0], l[1])

        try:
            sample_id_max, i_max, j_max = search_for_root(
                dtheta_interp,
                x,
                y,
                eps,
                l,
                grid_transform,
                inverse_direction=True,
                func0=dtheta_dr[i, j],
            )
            theta_max = theta_interp((i_max, j_max))

            sample_id_min, i_min, j_min = search_for_root(
                dtheta_interp,
                x,
                y,
                eps,
                l,
                grid_transform,
                inverse_direction=False,
                func0=dtheta_dr[i, j],
            )
            theta_min = theta_interp((i_min, j_min))

            # then do a linear search starting from min
            sample_id = sample_id_min
            inverse_direction = False

            theta_los = func_at_sample_id(
                sample_id,
                theta_interp,
                x,
                y,
                eps,
                l,
                grid_transform,
                inverse_direction=inverse_direction,
            )
            while theta_los < theta_max:
                sample_id += 1
                theta_los = func_at_sample_id(
                    sample_id,
                    theta_interp,
                    x,
                    y,
                    eps,
                    l,
                    grid_transform,
                    inverse_direction=inverse_direction,
                )

            sample_id_far_passive = sample_id
            i_far, j_far = sample_id_to_ij(
                sample_id_far_passive, x, y, eps, l, grid_transform, inverse_direction
            )

            pixels = rasterize_segment(i_max, j_max, i_far, j_far)
            shadow_mask[pixels[:, 0], pixels[:, 1]] = True

            if plot:
                samples = np.arange(
                    -10 - round(sample_id_max), 10 + round(sample_id_far_passive)
                )
                profile = theta_interp(
                    np.stack(
                        sample_id_to_ij(
                            samples,
                            x,
                            y,
                            eps,
                            l,
                            grid_transform,
                            inverse_direction=False,
                        ),
                        axis=-1,
                    )
                )

                plt.figure()
                plt.plot(samples, profile, marker="x")
                plt.ylabel("theta")
                plt.xlabel("subpixel sample id")
                plt.hlines(
                    theta_max, samples[0], samples[-1], linestyles="dashed", color="red"
                )
                plt.hlines(
                    theta_min,
                    samples[0],
                    samples[-1],
                    linestyles="dashed",
                    color="orange",
                )
                plt.vlines(
                    -sample_id_max,
                    min(profile),
                    max(profile),
                    linestyles="dashed",
                    color="red",
                )
                plt.vlines(
                    sample_id_far_passive,
                    min(profile),
                    max(profile),
                    linestyles="dashed",
                    color="green",
                )
                plt.show()

        except ValueError as e:
            # Went out of bounds of the interpolator in the search
            if "One of the requested xi is out of bounds" in str(e):
                continue
            else:
                raise e

    return shadow_mask


"""
Code below contains workflow to generate the masks starting from dem and GeocodingBackend (contains orbit). 
It has some mechanisms to split the processing on windows for memory considerations or parallelism.
"""


def overlapping_windows(
    src_width: int,
    src_height: int,
    win_width: int,
    win_height: int,
    pad_win: int,
) -> Generator[rasterio.windows.Window]:
    """
    Generate overlapping windows covering a raster.

    Each core window of size ``(win_width, win_height)`` is expanded by
    ``pad_win`` pixels on all sides to provide overlap with neighboring
    windows. Windows intersecting the raster boundary are clipped to the
    valid raster extent.

    Parameters
    ----------
    src_width : int
        Raster width in pixels.
    src_height : int
        Raster height in pixels.
    win_width : int
        Width of the non-overlapping core windows in pixels.
    win_height : int
        Height of the non-overlapping core windows in pixels.
    pad_win : int
        Number of pixels used to extend each window on all sides.

    Yields
    ------
    Generator[rasterio.windows.Window]
        Overlapping raster windows clipped to the raster extent.
    """

    big_window = rasterio.windows.Window(
        col_off=0, row_off=0, width=src_width, height=src_height
    )

    # Generate standard non-overlapping offsets
    offsets = product(range(0, src_width, win_width), range(0, src_height, win_height))

    for col_off, row_off in offsets:
        # Expand window coordinates by the overlap amount on all sides
        ext_window = rasterio.windows.Window(
            col_off=col_off - pad_win,
            row_off=row_off - pad_win,
            width=win_width + pad_win * 2,
            height=win_height + pad_win * 2,
        )
        # Clip to the actual image dimensions using intersection
        valid_window = ext_window.intersection(big_window)
        yield valid_window


def process_window(
    window: rasterio.windows.Window,
    global_dem: NDArray,
    global_dem_transform: Affine,
    dem_crs: rasterio.crs.CRS,
    geocoding_backend: GeocodingBackend,
    epsilon_slope: float = 5e-2,
    fractional_resolution_step_for_profiles: float = 0.1,
    only_boundary_pixels: bool = True,
    use_analytical_derivative_formulas: bool = False,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
]:
    """
    Compute foreslope, backslope, flat, layover, and shadow masks for a DEM
    window.

    The DEM is cropped to the provided window and the satellite geometry is
    computed using range-Doppler projection. Terrain slope classification
    (foreslope, backslope, flat) is performed by computing the DEM slope along the radar look direction.
    Layover and shadow regions are derived from range and look-angle
    gradients, augmented with profile-based passive-region analysis.

    Parameters
    ----------
    window : Window
        DEM window to process.
    global_dem : NDArray
        Full DEM array.
    global_dem_transform : Affine
        Georeferencing transform of the full DEM.
    dem_crs : CRS
        Coordinate reference system of the DEM.
    geocoding_backend: GeocodingBackend
        Backend to perform geocoding.
    epsilon_slope : float, default=5e-2
        Threshold separating foreslopes, backslopes, and flat terrain.
    fractional_resolution_step_for_profiles : float, default=0.1
        Sampling step, expressed as a fraction of the DEM resolution, used by
        the profile analysis for passive layover and shadow detection.
    only_boundary_pixels : bool, default=True
        Whether to run profile analysis only on active-region boundary pixels.
    use_analytical_derivative_formulas: bool, default=False
        Whether to use Olmsted[1] analytical derivative formulas for active layover and shadow detection.

    Returns
    -------
    tuple[
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    ]
    Foreslope, backslope, flat, layover, and shadow masks for the window.
    """

    # crop dem to window
    dem_transform = rasterio.windows.transform(window, global_dem_transform)
    dem = global_dem[window.toslices()]

    # range doppler projection
    sat, points_3D = compute_sat_points_3D(
        dem, dem_transform, dem_crs, geocoding_backend
    )

    # look direction computation
    look_dir = compute_look_dir_dem_crs(sat, points_3D, dem, dem_transform, dem_crs)

    # get resolution
    res_x, res_y = check_dem_get_res(dem_transform, dem_crs)

    ### foreslopes and backslopes classification
    # compute dem slope in look direction
    dh_dr = compute_slope(dem, res_x, res_y, look_dir)
    # classify slopes
    foreslope, backslope, flat = slope_classif(dh_dr, epsilon_slope=epsilon_slope)

    ### layover and shadow classification
    # Derivative computation
    R, theta = compute_R_theta(points_3D, sat)

    if use_analytical_derivative_formulas:
        dR_dr, dtheta_dr = derivatives_analytic(
            sat,
            points_3D,
            dem_transform,
            dem_crs,
            look_dir,
        )
    else:
        #  computation of derivatives. do the same as done for dh_dr
        dR_dr = compute_slope(R, res_x, res_y, look_dir)
        dtheta_dr = compute_slope(theta, res_x, res_y, look_dir)

    # Run profile analysis algorithm to get passive regions
    layover_mask = compute_layover_with_passive(
        dR_dr,
        R,
        look_dir,
        dem_transform,
        frac_resolution_step=fractional_resolution_step_for_profiles,
        plot=False,
        only_boundary_pixels=only_boundary_pixels,
    )

    shadow_mask = compute_shadow_with_passive(
        dtheta_dr,
        theta,
        look_dir,
        dem_transform,
        frac_resolution_step=fractional_resolution_step_for_profiles,
        plot=False,
        only_boundary_pixels=only_boundary_pixels,
    )

    return foreslope, backslope, flat, layover_mask, shadow_mask


def create_windows(
    height: int, width: int, win_size: int, overlap: float = 0
) -> list[rasterio.windows.Window]:
    """
    Helper to create windows on a raster given its shape, the window size and overlap.

    Parameters
    ----------
    height : int
        Total raster height.
    width : int
        Total raster width.
    win_size : int
        Window Size (same in both dimensions).
    overlap: float, default 0
        How much overlap to have between windows. In [0 - 0.5] interval. It is at most 0.5 for practical reasons.
        With overlap=0, windows are non overlapping tiles that cover the image.
        To create overlap, windows are padded: the location of the center remains
        the same but some overlap will be present between adjacent windows.

    Returns
    -------
    list[rasterio.windows.Window]
    """
    assert (win_size <= height) and (win_size <= width), "Window too big in a dimension"
    assert overlap <= 0.5 and overlap >= 0, "overlap should be in the [0, 0.5] interval"
    pad_win = int(win_size * overlap / (2 * (1 - overlap)))
    windows = list(overlapping_windows(width, height, win_size, win_size, pad_win))
    return windows


def compute_masks(
    dem: NDArray,
    transform: Affine,
    dem_crs: Any,
    geocoding_backend: GeocodingBackend,
    epsilon_slope: float = 5e-2,
    fractional_resolution_step_for_profiles: float = 0.1,
    only_boundary_pixels: bool = True,
    use_analytical_derivative_formulas: bool = False,
    win_size: Optional[int] = None,
    overlap: float = 0,
    ncpu: int = 1,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
]:
    """
    Compute foreslope, backslope, flat, layover, and shadow masks from a DEM.

    Parameters
    ----------
    dem : NDArray
        DEM array.
    transform : Any
        DEM geotransform.
    dem_crs : Any
        DEM CRS.
    geocoding_backend: GeocodingBackend
        Backend to perform geocoding.
    epsilon_slope : float, default=5e-2
        Threshold separating foreslopes, backslopes, and flat terrain.
    fractional_resolution_step_for_profiles : float, default=0.1
        Sampling step, expressed as a fraction of the DEM resolution, used by
        the profile analysis for passive layover and shadow detection.
    only_boundary_pixels : bool, default=True
        Whether to run profile analysis only on active-region boundary pixels.
    use_analytical_derivative_formulas: bool, default=False
        Whether to use Olmsted[1] analytical derivative formulas for active layover and shadow detection.
    win_size: Optional[int], default=None
        window size. If None, the processing will be done on the whole dem raster without splitting into windows.
    overlap: float, default=0
        How much overlap to have between windows. In [0 - 0.5] interval. It is at most 0.5 for practical reasons.
        With overlap=0, windows are non overlapping tiles that cover the image.
        To create overlap, windows are padded: the location of the center remains
        the same but some overlap will be present between adjacent windows.
    ncpu : int, default=1
        Number of threads. If 1, processing is performed sequentially.

    Returns
    -------
    tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_],
          NDArray[np.bool_], NDArray[np.bool_]]
        Foreslope, backslope, flat, layover, and shadow masks.
    """
    height, width = dem.shape

    def process_one_window(win: Any) -> tuple:
        return (
            win,
            *process_window(
                win,
                dem,
                transform,
                dem_crs,
                geocoding_backend,
                epsilon_slope=epsilon_slope,
                fractional_resolution_step_for_profiles=fractional_resolution_step_for_profiles,
                only_boundary_pixels=only_boundary_pixels,
                use_analytical_derivative_formulas=use_analytical_derivative_formulas,
            ),
        )

    if win_size is None:
        win, foreslope, backslope, flat, layover, shadow = process_one_window(
            rasterio.windows.Window(col_off=0, row_off=0, width=width, height=height)
        )
        return foreslope, backslope, flat, layover, shadow

    windows = create_windows(height, width, win_size, overlap)

    foreslope = np.zeros((height, width), dtype=bool)
    backslope = np.zeros((height, width), dtype=bool)
    flat = np.zeros((height, width), dtype=bool)
    layover = np.zeros((height, width), dtype=bool)
    shadow = np.zeros((height, width), dtype=bool)

    if ncpu == 1:
        results = map(process_one_window, windows)

        for (
            win,
            foreslope_win,
            backslope_win,
            flat_win,
            layover_win,
            shadow_win,
        ) in tqdm(results, total=len(windows)):
            win_slice = win.toslices()

            foreslope[win_slice] |= foreslope_win
            backslope[win_slice] |= backslope_win
            flat[win_slice] |= flat_win
            layover[win_slice] |= layover_win
            shadow[win_slice] |= shadow_win

    else:
        with ThreadPoolExecutor(max_workers=ncpu) as executor:
            results = executor.map(process_one_window, windows)

            for (
                win,
                foreslope_win,
                backslope_win,
                flat_win,
                layover_win,
                shadow_win,
            ) in tqdm(results, total=len(windows)):
                win_slice = win.toslices()

                foreslope[win_slice] |= foreslope_win
                backslope[win_slice] |= backslope_win
                flat[win_slice] |= flat_win
                layover[win_slice] |= layover_win
                shadow[win_slice] |= shadow_win

    return foreslope, backslope, flat, layover, shadow
