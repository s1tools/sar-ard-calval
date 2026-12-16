"""Tests of the detection of the complex backscatter (scales, nodata)."""

import numpy as np
import pytest

from coregistration.resample import (
    deramp,
    decimate,
    detect,
    detect_plain,
    detect_tiled,
    remove_phases,
    unflatten,
    zoom,
)


def constant_image(amplitude=3.0, shape=(32, 32)):
    return np.full(shape, amplitude * np.exp(1j * 0.7), dtype=np.complex64)  # phase is ignored


@pytest.mark.parametrize(
    "scale, expected", [("amplitude", 3.0), ("intensity", 9.0), ("dB", 10 * np.log10(9.0))]
)
def test_scales_of_a_constant_image(scale, expected):
    out = detect(constant_image(), factor=2, scale=scale)

    # far from the borders (the filter pads with zeros), the value is the one of the image
    assert out[16, 16] == pytest.approx(expected, rel=1e-4)


def test_nodata_is_nan_in_the_output_and_nowhere_else():
    arr = constant_image()
    arr[:3, :] = np.nan

    for scale in ["amplitude", "intensity", "dB"]:
        out = detect(arr, scale=scale)
        np.testing.assert_array_equal(np.isnan(out), np.isnan(arr))


def test_tiled_skips_the_windows_without_data():
    full = constant_image(shape=(64, 128))
    full[:, 64:] = np.nan  # the right half has no data: with margin 0, its tiles are all NaN
    calls = []

    def get_slc(rows, cols):
        calls.append((rows, cols))
        return full[rows, cols]

    out = detect_tiled(get_slc, full.shape, scale="intensity", tile_size=(64, 32), margin=0)

    np.testing.assert_array_equal(np.isnan(out), np.isnan(full))
    np.testing.assert_allclose(out[8:-8, 8:24], 9.0, rtol=1e-3)  # inside the first tile (margin 0)
    assert len(calls) == 4  # the tiles are all read; detect is not run on the 2 empty ones


def test_remove_phases_is_deramp_of_unflatten_with_one_exponential():
    rng = np.random.default_rng(0)
    slc = (rng.standard_normal((50, 60)) + 1j * rng.standard_normal((50, 60))).astype(np.complex64)
    slc[3, 4] = np.nan
    azimuth = rng.uniform(-50, 50, slc.shape)
    flattening = rng.uniform(-3000, 3000, slc.shape)  # large phases: the wrapping keeps the precision

    out = remove_phases(slc, azimuth, flattening)

    assert out.dtype == np.complex64
    np.testing.assert_allclose(out, deramp(unflatten(slc, flattening), azimuth), atol=2e-6)
    assert np.isnan(out[3, 4])


# --- detect_plain: products without the phase layers -------------------------------


@pytest.mark.parametrize(
    "scale, expected", [("amplitude", 3.0), ("intensity", 9.0), ("dB", 20 * np.log10(3.0))]
)
def test_plain_scales(scale, expected):
    arr = constant_image()  # phase is ignored

    out = detect_plain(arr, scale)

    assert out.dtype == np.float32
    np.testing.assert_allclose(out, expected, rtol=1e-5)


def test_plain_nodata_is_nan_and_db_of_zero_amplitude_is_nan():
    arr = np.array([[0.0, 2.0], [3.0, np.nan]], dtype=np.complex64)

    np.testing.assert_array_equal(np.isnan(detect_plain(arr, "amplitude")), [[False, False], [False, True]])
    np.testing.assert_array_equal(np.isnan(detect_plain(arr, "dB")), [[True, False], [False, True]])


# --- zoom ----------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(16, 24), (15, 21)])  # even and odd sizes
@pytest.mark.parametrize("factor", [2, 3])
def test_zoom_keeps_the_original_samples(shape, factor):
    rng = np.random.default_rng(0)
    arr = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)

    out = zoom(arr, factor)

    assert out.shape == (factor * shape[0], factor * shape[1])
    assert out.dtype == np.complex64
    np.testing.assert_allclose(out[::factor, ::factor], arr, atol=1e-5)


def test_zoom_interpolates_a_band_limited_signal_exactly():
    rows, cols = np.mgrid[0:16, 0:32]
    f = lambda r, c: np.exp(2j * np.pi * (2 * r / 16 + 3 * c / 32))  # periodic, in the band
    out = zoom(f(rows, cols).astype(np.complex64), 2)

    rows2, cols2 = np.mgrid[0:32, 0:64] / 2
    np.testing.assert_allclose(out, f(rows2, cols2), atol=1e-5)


def test_zoom_factor_one_is_a_copy():
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)

    out = zoom(arr, 1)

    np.testing.assert_array_equal(out, arr)
    assert out is not arr


def test_zoom_nodata_spreads_to_the_zoomed_pixels_of_the_nan_only():
    arr = np.ones((8, 8), dtype=np.complex64)
    arr[2, 3] = np.nan

    out = zoom(arr, 2)

    expected = np.zeros((16, 16), dtype=bool)
    expected[4:6, 6:8] = True
    np.testing.assert_array_equal(np.isnan(out), expected)


@pytest.mark.parametrize("factor", [0, -1, 1.5, "2"])
def test_zoom_rejects_an_invalid_factor(factor):
    with pytest.raises(ValueError, match="integer"):
        zoom(np.ones((4, 4), dtype=np.float32), factor)


def test_zoom_rejects_a_non_2d_array():
    with pytest.raises(ValueError, match="2D"):
        zoom(np.ones(8, dtype=np.float32), 2)


# --- decimate ------------------------------------------------------------------------


def test_decimate_shape_and_constant_image():
    arr = np.full((40, 60), 5.0, dtype=np.float32)

    out = decimate(arr, 2)

    assert out.shape == (20, 30) and out.dtype == np.float32
    np.testing.assert_allclose(out[4:-4, 4:-4], 5.0, rtol=1e-5)  # the borders are zero padded


def test_decimate_gain_is_the_gaussian_gain():
    sigma, f = 0.75, 0.25  # f: new Nyquist of a decimation by 2, cycles per pixel
    n = np.arange(64)
    arr = np.tile(1 + np.cos(2 * np.pi * f * n), (8, 1)).astype(np.float32)  # constant along the rows

    out = decimate(arr, 2, sigma)

    gain = np.exp(-2 * np.pi**2 * sigma**2 * f**2)  # -6 dB
    expected = 1 + gain * np.cos(2 * np.pi * f * n[::2])
    np.testing.assert_allclose(out[2, 8:-8], expected[8:-8], atol=2e-3)


def test_decimate_keeps_the_positive_values_positive():
    rng = np.random.default_rng(0)
    arr = rng.exponential(size=(64, 64)) ** 4  # speckle-like, large dynamic range

    assert (decimate(arr, 2) >= 0).all()


def test_decimate_factor_one_is_a_copy():
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)

    out = decimate(arr, 1)

    np.testing.assert_array_equal(out, arr)
    assert out is not arr


@pytest.mark.parametrize(
    "arr, factor, sigma, message",
    [
        (np.ones((4, 4), dtype=np.float32), 0, 0.75, "integer"),
        (np.ones(4, dtype=np.float32), 2, 0.75, "2D"),
        (np.ones((4, 4), dtype=np.complex64), 2, 0.75, "real"),
        (np.ones((5, 4), dtype=np.float32), 2, 0.75, "multiple"),
        (np.full((4, 4), np.nan, dtype=np.float32), 2, 0.75, "NaN"),
        (np.ones((4, 4), dtype=np.float32), 2, None, "sigma"),
        (np.ones((4, 4), dtype=np.float32), 2, 0, "sigma"),
        (np.ones((4, 4), dtype=np.float32), 2, -1.0, "sigma"),
    ],
)
def test_decimate_rejects_invalid_inputs(arr, factor, sigma, message):
    with pytest.raises(ValueError, match=message):
        decimate(arr, factor, sigma)


# --- detect_tiled --------------------------------------------------------------------


def smooth_complex_image(shape, seed=0):
    """Band-limited speckle-like complex image (spectrum inside +-0.2 cycles/pixel)."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :]
    band = (np.abs(fy) < 0.2) & (np.abs(fx) < 0.2)
    return np.fft.ifft2(np.fft.fft2(noise) * band).astype(np.complex64)


@pytest.mark.parametrize("scale", ["amplitude", "intensity", "dB"])
def test_tiled_matches_the_untiled_detection_away_from_the_borders(scale):
    image = smooth_complex_image((90, 150))  # not a multiple of the tiles

    tiled = detect_tiled(
        lambda rows, cols: image[rows, cols], image.shape, scale=scale, tile_size=(32, 48), margin=16
    )
    whole = detect(image, 2, scale)

    assert tiled.shape == image.shape and tiled.dtype == np.float32
    assert np.isfinite(tiled).all()  # every pixel was written
    inner = (slice(16, -16), slice(16, -16))
    np.testing.assert_allclose(tiled[inner], whole[inner], rtol=2e-2, atol=2e-2)


def test_tiled_requests_windows_inside_the_image_with_the_margin():
    shape, tile, margin = (70, 100), (32, 48), 8
    windows = []

    def get_slc(rows, cols):
        windows.append((rows, cols))
        return np.ones((rows.stop - rows.start, cols.stop - cols.start), dtype=np.complex64)

    detect_tiled(get_slc, shape, tile_size=tile, margin=margin)

    assert len(windows) == 3 * 3  # ceil(70 / 32) x ceil(100 / 48)
    for rows, cols in windows:
        assert 0 <= rows.start < rows.stop <= shape[0] and 0 <= cols.start < cols.stop <= shape[1]
        assert rows.stop - rows.start <= tile[0] + 2 * margin
        assert cols.stop - cols.start <= tile[1] + 2 * margin
    assert windows[0] == (slice(0, 32 + margin), slice(0, 48 + margin))  # clipped at the corner
    assert windows[4] == (slice(32 - margin, 70), slice(48 - margin, 100))  # clipped at the far edge


def test_tiled_rejects_a_window_of_the_wrong_shape():
    with pytest.raises(ValueError, match="get_slc returned shape"):
        detect_tiled(lambda rows, cols: np.ones((3, 3), dtype=np.complex64), (20, 20))


@pytest.mark.parametrize("tile_size, margin", [((0, 8), 4), ((8, 0), 4), ((8, 8), -1)])
def test_tiled_rejects_invalid_tile_size_or_margin(tile_size, margin):
    with pytest.raises(ValueError, match="Invalid tile_size"):
        detect_tiled(lambda rows, cols: None, (20, 20), tile_size=tile_size, margin=margin)


# --- detection on the zoomed grid (decimate=False) -----------------------------------


@pytest.mark.parametrize("scale, expected", [("amplitude", 3.0), ("intensity", 9.0), ("dB", 10 * np.log10(9.0))])
def test_detect_without_decimation_stays_on_the_zoomed_grid(scale, expected):
    arr = constant_image(shape=(16, 24))

    out = detect(arr, factor=2, scale=scale, decimate=False)

    assert out.shape == (32, 48) and out.dtype == np.float32
    np.testing.assert_allclose(out, expected, rtol=1e-5)  # no filter: no border effect on a constant


def test_detect_without_decimation_keeps_the_original_samples():
    image = smooth_complex_image((32, 48))

    out = detect(image, factor=2, scale="amplitude", decimate=False)

    np.testing.assert_allclose(out[::2, ::2], np.abs(image), atol=1e-5)  # sample [2i, 2j] is pixel [i, j]


def test_detect_without_decimation_nodata_is_the_zoomed_nan_pixels():
    arr = constant_image(shape=(8, 8))
    arr[2, 3] = np.nan

    out = detect(arr, factor=2, scale="dB", decimate=False)

    expected = np.zeros((16, 16), dtype=bool)
    expected[4:6, 6:8] = True
    np.testing.assert_array_equal(np.isnan(out), expected)


def test_tiled_without_decimation_matches_the_untiled_detection_away_from_the_borders():
    image = smooth_complex_image((90, 150))

    tiled = detect_tiled(
        lambda rows, cols: image[rows, cols], image.shape, tile_size=(32, 48), margin=16, decimate=False
    )
    whole = detect(image, 2, "amplitude", decimate=False)

    assert tiled.shape == (180, 300)
    assert np.isfinite(tiled).all()
    inner = (slice(32, -32), slice(32, -32))
    np.testing.assert_allclose(tiled[inner], whole[inner], rtol=2e-2, atol=2e-2)
