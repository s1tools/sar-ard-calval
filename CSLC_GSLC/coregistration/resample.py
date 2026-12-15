"""Centering of the spectrum of the OPERA CSLC-S1 before zooming and detection."""

from __future__ import annotations

from typing import Callable, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample, resample_poly


def deramp(
    slc: NDArray[np.complex64], azimuth_carrier_phase: NDArray[np.float64]
) -> NDArray[np.complex64]:
    """
    Removes the azimuth carrier phase (the TOPS azimuth phase ramp) from the CSLC, as in the
    OPERA Cal/Val ALE notebook: slc * conj(exp(1j * azimuth_carrier_phase)).
    The phase is in radians, same shape as the CSLC (layer data/azimuth_carrier_phase of the
    product). NaNs (nodata) are kept.
    """
    return (slc * np.exp(-1j * azimuth_carrier_phase)).astype(np.complex64)


def unflatten(
    slc: NDArray[np.complex64], flattening_phase: NDArray[np.float64]
) -> NDArray[np.complex64]:
    """
    Removes the flattening phase from the CSLC (the range phase added when the CSLC was
    flattened with the topography), as in the OPERA Cal/Val ALE notebook:
    slc * conj(exp(1j * flattening_phase)).
    The phase is in radians, same shape as the CSLC (layer data/flattening_phase of the
    product). NaNs (nodata) are kept.
    """
    return (slc * np.exp(-1j * flattening_phase)).astype(np.complex64)


def remove_phases(
    slc: NDArray[np.complex64],
    azimuth_carrier_phase: NDArray[np.float64],
    flattening_phase: NDArray[np.float64],
) -> NDArray[np.complex64]:
    """
    deramp(unflatten(slc, flattening_phase), azimuth_carrier_phase) with a single complex
    exponential: the two phases (radians, float64) are added and wrapped to [-pi, pi], then
    converted to float32 (error ~1e-7 rad, the wrapping keeps the precision for the large
    flattening phases) and the exponential is computed in complex64. About 4 times faster
    than the two calls. NaNs (nodata) are kept.
    """
    phase = azimuth_carrier_phase + flattening_phase
    phase -= (2 * np.pi) * np.round(phase / (2 * np.pi))
    return slc * np.exp(np.complex64(-1j) * phase.astype(np.float32))


def zoom(arr: NDArray, factor: int) -> NDArray:
    """
    Fourier zoom (zero-padding of the spectrum) of a 2D array by an integer factor along both
    axes. The output has shape (factor * rows, factor * cols) and the same dtype as the input
    (complex64 stays complex64). Sample [factor * i, factor * j] of the output is the sample
    [i, j] of the input, so the original pixel centres are kept on the zoomed grid.

    The array should have its spectrum centered (see deramp and unflatten), otherwise the
    band wraps around when padded. The FFT is periodic: the zoomed values within a few pixels
    of the borders are affected by the opposite border (ringing).
    NaNs (nodata) are replaced by 0 before the FFT, and the zoomed pixels that come from a
    NaN pixel (nearest neighbour) are NaN in the output.
    """
    if not isinstance(factor, (int, np.integer)) or factor < 1:
        raise ValueError(f"The zoom factor must be an integer >= 1, got {factor!r}")
    if arr.ndim != 2:
        raise ValueError(f"A 2D array is expected, got {arr.ndim} dimensions")

    nodata = np.isnan(arr)
    has_nodata = nodata.any()
    if has_nodata:
        arr = np.where(nodata, 0, arr)
    if factor == 1:
        out = arr.copy()
    else:
        rows, cols = arr.shape
        out = resample(arr, factor * cols, axis=1)
        out = resample(out, factor * rows, axis=0)
        out = out.astype(arr.dtype, copy=False)
    if has_nodata:
        out[np.repeat(np.repeat(nodata, factor, axis=0), factor, axis=1)] = np.nan
    return out


def decimate(arr: NDArray, factor: int, sigma: float = 0.75) -> NDArray:
    """
    Anti-aliasing low-pass filter and decimation of a real 2D array by an integer factor
    along both axes. The output has shape (rows / factor, cols / factor) and sample [i, j]
    of the output is sample [factor * i, factor * j] of the input, so the pixel centres stay
    aligned (inverse of zoom).

    The filter is a Gaussian of standard deviation sigma, in pixels of the input (the zoomed
    image), truncated at 4 sigma, applied by scipy.signal.resample_poly (only the kept
    samples are computed). Its gain is exp(-2 pi^2 sigma^2 f^2) at the frequency f in
    cycles/pixel of the input: -6 dB at the new Nyquist (f = 0.25 for factor 2) for
    sigma = 0.75 (the default), -10.7 dB for sigma = 1. The kernel is positive, so the
    filtered values are not negative for a positive input, and its support is finite (the
    borders are padded with zeros).

    The shape must be a multiple of the factor, and the array must be real and without NaN
    (a NaN would spread to the neighbours).
    """
    if not isinstance(factor, (int, np.integer)) or factor < 1:
        raise ValueError(f"The decimation factor must be an integer >= 1, got {factor!r}")
    if arr.ndim != 2:
        raise ValueError(f"A 2D array is expected, got {arr.ndim} dimensions")
    if np.iscomplexobj(arr):
        raise ValueError("A real array is expected: decimate the detected image, not the complex one")
    rows, cols = arr.shape
    if rows % factor or cols % factor:
        raise ValueError(f"The shape {arr.shape} is not a multiple of the factor {factor}")
    if np.isnan(arr).any():
        raise ValueError("The array contains NaNs")
    if sigma is None or not sigma > 0:
        raise ValueError(f"sigma must be a number > 0, got {sigma!r}")
    if factor == 1:
        return arr.copy()

    radius = int(np.ceil(4 * sigma))
    taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    taps /= taps.sum()
    out = resample_poly(arr, 1, factor, axis=1, window=taps, padtype="constant")
    out = resample_poly(out, 1, factor, axis=0, window=taps, padtype="constant")
    return out.astype(arr.dtype, copy=False)


_decimate = decimate  # detect has a parameter named decimate


def detect(
    slc: NDArray[np.complex64],
    factor: int = 2,
    scale: Literal["amplitude", "intensity", "dB"] = "amplitude",
    sigma: float = 0.75,
    decimate: bool = True,
) -> NDArray[np.float32]:
    """
    Detection of a complex image (modulus, intensity or dB) without aliasing: the image is
    zoomed by `factor` (zoom), detected on the zoomed grid, low-pass filtered and decimated
    back to the original grid (decimate, with the Gaussian of standard deviation sigma, in
    pixels of the zoomed image). The result has the shape of the input.

    With decimate=False the detected image stays on the zoomed grid, without filter
    (sigma is ignored): the shape is factor times the one of the input, and sample
    [factor * i, factor * j] is at the position of the pixel [i, j] of the input. The
    values are the detected values of the zoomed image, not an average: the speckle is
    sampled `factor` times more densely, and the image is smoother than a plain detection.

    The input must have its spectrum centered (see deramp and unflatten), and NaN where there
    is no data. The filter is positive (no negative values), so the detected quantity is
    computed on the zoomed grid and filtered, and the squaring does not alias:
    - amplitude: |s| is filtered and decimated;
    - intensity: |s|^2 is filtered and decimated;
    - dB: |s|^2 is filtered and decimated, and the 10 log10 is taken last, on the original
      grid. The filter must average the power: the log before the filter would make it
      average dB values (a biased geometric mean), with large negative values at the nulls of
      the speckle. The log after the filter adds little aliasing (0.02 dB rms against a
      zoom x4 result, measured on one tile) because the filtered intensity is smooth.

    The output is NaN where the input is NaN. For dB it is also NaN where the filtered
    intensity is 0. The zeros put in place of the nodata for the FFT make the values within a
    few pixels of the nodata, and of the borders of the array, less reliable (see
    detect_tiled).
    """
    assert scale in ["amplitude", "intensity", "dB"]
    nodata = np.isnan(slc)

    zoomed = zoom(slc, factor)  # NaN where the input is NaN
    detected = np.nan_to_num(np.abs(zoomed), nan=0.0)
    if scale != "amplitude":
        detected = detected**2
    if decimate:
        out = _decimate(detected, factor, sigma).astype(np.float32, copy=False)
    else:
        out = detected.astype(np.float32, copy=False)
        nodata = np.isnan(zoomed)  # the zoomed pixels that come from a NaN pixel

    if scale == "dB":
        with np.errstate(divide="ignore"):
            out = np.where(out > 0, 10 * np.log10(out), np.nan).astype(np.float32)
    out[nodata] = np.nan
    return out


def detect_plain(
    slc: NDArray[np.complex64],
    scale: Literal["amplitude", "intensity", "dB"] = "amplitude",
) -> NDArray[np.float32]:
    """
    Plain detection of a complex image, without zoom or filter, for the products that do not
    have the azimuth carrier phase and the flattening phase (see detect): amplitude is |s|,
    intensity is |s|^2, dB is 20 log10 |s|. The output has the shape of the input and is NaN
    where the input is NaN. For dB it is also NaN where |s| is 0 (nodata).
    """
    assert scale in ["amplitude", "intensity", "dB"]
    amplitude = np.abs(slc)  # float32, NaNs are kept
    if scale == "amplitude":
        return amplitude
    if scale == "intensity":
        return amplitude**2
    with np.errstate(divide="ignore"):
        return np.where(amplitude > 0, 20 * np.log10(amplitude), np.nan).astype(np.float32)


def detect_tiled(
    get_slc: Callable[[slice, slice], NDArray[np.complex64]],
    shape: tuple[int, int],
    factor: int = 2,
    scale: Literal["amplitude", "intensity", "dB"] = "amplitude",
    sigma: float = 0.75,
    tile_size: tuple[int, int] = (1024, 2048),
    margin: int = 64,
    decimate: bool = True,
) -> NDArray[np.float32]:
    """
    detect (with the same factor, scale, sigma and decimate) on an image of the given shape
    (rows, cols), processed by tiles to limit the memory (the zoomed tile is factor^2 times
    larger than the tile). The result has the given shape, or factor times more rows and
    columns if decimate is False (the image stays on the zoomed grid).

    get_slc(rows, cols) returns the complex image of the window given by two slices, already
    unflattened and deramped (so that the layers are read and corrected window by window).
    Each tile of tile_size (rows, cols) is processed with `margin` more pixels on each side
    (not beyond the image), that are dropped from the result, so that the periodic
    boundaries of the FFT of the zoom only affect the margin, except at the borders of the
    image. With sigma = 0.75, a margin of 16 pixels already gives the same result as 64 to
    0.01 % (measured on one tile).
    The windows without any data (all NaN) are not processed: the output is NaN there.
    """
    height, width = shape
    tile_rows, tile_cols = tile_size
    if tile_rows < 1 or tile_cols < 1 or margin < 0:
        raise ValueError(f"Invalid tile_size {tile_size} or margin {margin}")

    k = 1 if decimate else factor  # output pixels per pixel of the input
    out = np.empty((k * height, k * width), dtype=np.float32)
    for r0 in range(0, height, tile_rows):
        r1 = min(r0 + tile_rows, height)
        w_r0, w_r1 = max(r0 - margin, 0), min(r1 + margin, height)
        for c0 in range(0, width, tile_cols):
            c1 = min(c0 + tile_cols, width)
            w_c0, w_c1 = max(c0 - margin, 0), min(c1 + margin, width)

            slc = get_slc(slice(w_r0, w_r1), slice(w_c0, w_c1))
            if slc.shape != (w_r1 - w_r0, w_c1 - w_c0):
                raise ValueError(
                    f"get_slc returned shape {slc.shape}, expected {(w_r1 - w_r0, w_c1 - w_c0)}"
                )
            if np.isnan(slc).all():  # no data in the window: nothing to detect
                out[k * r0 : k * r1, k * c0 : k * c1] = np.nan
                continue
            detected = detect(slc, factor, scale, sigma, decimate)
            out[k * r0 : k * r1, k * c0 : k * c1] = detected[
                k * (r0 - w_r0) : k * (r1 - w_r0), k * (c0 - w_c0) : k * (c1 - w_c0)
            ]
    return out
