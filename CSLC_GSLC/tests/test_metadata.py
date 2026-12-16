"""Tests of the Doppler model of the CSLC-S1 bursts (synthetic, no data)."""

from datetime import datetime, timedelta

import h5py
import numpy as np
import pytest

from phase_discontinuities import metadata
from phase_discontinuities.metadata import BurstDoppler, BurstRadarMetadata

T0 = datetime(2026, 8, 3, 13, 51, 24, 929594)
DT = 0.002055556


def make_doppler(dc_poly=(-31.4, 12628.6, -1.6e6), krot=7600.0):
    return BurstDoppler(
        mid_swath_slrt=0.00545,
        az_fm_t0=0.0053353,
        az_fm_poly=(-2328.8, 450258.4, -7.89e7),
        dc_t0=0.0053404,
        dc_poly=dc_poly,
        krot=krot,
    )


def make_meta(start=T0, burst_id="T071_151216_IW1", **kwargs):
    params = dict(
        burst_id=burst_id,
        sensing_start=start,
        n_lines=1497,
        n_samples=21389,
        azimuth_time_interval=DT,
        range_sampling_rate=64345238.0,
        slant_range_time=0.0053353,
        first_valid_line=19,
        last_valid_line=1479,
        first_valid_sample=332,
        last_valid_sample=20786,
        doppler=make_doppler(),
        azimuth_pixel_spacing=14.07,
    )
    params.update(kwargs)
    return BurstRadarMetadata(**params)


def test_frequency_at_the_burst_center_of_mid_swath_is_the_centroid():
    model = make_doppler()
    mid = model.mid_swath_slrt
    assert model.ref_time(mid) == pytest.approx(0)
    assert model.frequency(0.0, mid) == pytest.approx(model.centroid(mid))


def test_tops_doppler_rate():
    model = make_doppler()
    ka = model.fm_rate(model.mid_swath_slrt)
    assert ka < 0
    # the rate of the TOPS data is positive and larger than the steering-free FM rate in magnitude
    assert model.rate(model.mid_swath_slrt) == pytest.approx(ka * 7600.0 / (ka - 7600.0))
    assert model.rate(model.mid_swath_slrt) > 0
    # frequency slope in azimuth
    f = model.frequency(np.array([0.0, 1.0]), model.mid_swath_slrt)
    assert f[1] - f[0] == pytest.approx(model.rate(model.mid_swath_slrt))


def test_burst_geometry():
    meta = make_meta()
    assert meta.mid_line == 748
    assert meta.eta(748) == pytest.approx(0)
    assert meta.eta(749) == pytest.approx(DT)
    assert meta.line_times(0, T0) == pytest.approx(0)
    assert meta.line_times(10, T0 + timedelta(seconds=2)) == pytest.approx(10 * DT - 2)
    assert meta.line_times(1496, T0) == pytest.approx(1496 * DT)  # last line
    assert meta.slant_range_times(0) == pytest.approx(meta.slant_range_time)
    assert meta.slant_range_times(64345238) == pytest.approx(meta.slant_range_time + 1)


def test_overlap_interval_and_delta_f_of_identical_bursts():
    # two bursts with the same model, the second one starts 2.7565 s later
    cycle = 2.7565
    a = make_meta()
    b = make_meta(start=T0 + timedelta(seconds=cycle), burst_id="T071_151217_IW1")
    begin, end = metadata.azimuth_overlap_times(a, b)
    assert begin == pytest.approx(cycle)
    assert end == pytest.approx(1496 * DT)
    # valid lines only: shorter overlap
    begin_v, end_v = metadata.azimuth_overlap_times(a, b, valid_only=True)
    assert begin_v == pytest.approx(cycle + 19 * DT)
    assert end_v == pytest.approx(1479 * DT)

    overlap = metadata.overlap_doppler(a, b)
    assert overlap.times[0] >= begin and overlap.times[-1] <= end
    assert overlap.times[-1] - overlap.times[0] == pytest.approx(end - begin, abs=DT)
    # same model: f_a - f_b = k_t(slrt) * (mid_b - mid_a) exactly
    expected = a.doppler.rate(overlap.slrt) * cycle
    np.testing.assert_allclose(overlap.delta_f, np.broadcast_to(expected, overlap.delta_f.shape), rtol=1e-9)
    assert 4000 < overlap.delta_f.mean() < 6000  # order of magnitude of the 4.8 kHz of S-1 IW1


def test_no_overlap_raises():
    a = make_meta()
    b = make_meta(start=T0 + timedelta(seconds=10), burst_id="T071_151217_IW1")
    with pytest.raises(ValueError, match="No azimuth overlap"):
        metadata.azimuth_overlap_times(a, b)


def test_overlap_restricted_to_common_slant_range_times():
    a = make_meta()
    b = make_meta(
        start=T0 + timedelta(seconds=2.7565),
        burst_id="T071_151217_IW1",
        slant_range_time=a.slant_range_time + 1000 / a.range_sampling_rate,  # starts 1000 samples later
    )
    overlap = metadata.overlap_doppler(a, b)
    assert len(overlap.slrt) == a.n_samples - 1000
    assert overlap.slrt[0] >= b.slant_range_times(0) - 1e-15


C = metadata.SPEED_OF_LIGHT
LATITUDE = 36.0
ORBIT_RADIUS = 7_071_000.0
ORBIT_SPEED = 7594.0


def write_polynomial(group, coeffs, t0, std=C / 2):
    """Polynomial in the ISCE3 convention of the product: x = (slant range - mean) / std."""
    group["coeffs"] = np.array(coeffs)
    group["mean"] = t0 * C / 2
    group["std"] = std
    group["order"] = len(coeffs) - 1


def write_cslc(path, start, burst_id, poly_std=C / 2, dt=DT):
    """Minimal CSLC-S1 file with the metadata read by read_burst_radar_metadata."""
    n_lines = 1497
    fmt = lambda t: t.strftime(metadata.TIME_FORMAT)
    with h5py.File(path, "w") as h5:
        h5["identification/burst_id"] = burst_id.lower().encode()
        meta = h5.create_group("metadata/processing_information/input_burst_metadata")
        meta["sensing_start"] = fmt(start).encode()
        meta["shape"] = np.array([n_lines, 21389])
        meta["azimuth_time_interval"] = dt
        meta["range_sampling_rate"] = 64345238.0
        meta["slant_range_time"] = 0.0053353
        meta["azimuth_steering_rate"] = 0.0277
        meta["wavelength"] = 0.0554
        meta["center"] = np.array([-116.43, LATITUDE])
        write_polynomial(meta.create_group("doppler"), [-20.0, 1e4, -1e6], 0.00535, poly_std)
        write_polynomial(meta.create_group("azimuth_fm_rate"), [-2310.0, 4e5, -7e7], 0.00534, poly_std)
        loc = h5.create_group("metadata/processing_information/inputs/burst_location_parameters")
        for k, v in dict(first_valid_line=19, last_valid_line=1479, first_valid_sample=332, last_valid_sample=20786).items():
            loc[k] = v
        orbit = h5.create_group("metadata/orbit")
        orbit["reference_epoch"] = fmt(start - timedelta(seconds=100)).encode()
        t = 100 + np.arange(12) * 10.0 - 40
        orbit["time"] = t
        # circular orbit of radius ORBIT_RADIUS at the speed ORBIT_SPEED, in the equatorial plane
        theta = ORBIT_SPEED / ORBIT_RADIUS * t
        for c, (pos, vel) in zip("xyz", [(np.cos(theta), -np.sin(theta)), (np.sin(theta), np.cos(theta)), (0 * theta, 0 * theta)]):
            orbit[f"position_{c}"] = ORBIT_RADIUS * pos
            orbit[f"velocity_{c}"] = ORBIT_SPEED * vel


def test_read_burst_radar_metadata(tmp_path):
    path = tmp_path / "cslc.h5"
    write_cslc(path, T0, "T071_151216_IW1")
    meta = metadata.read_burst_radar_metadata(path)
    assert meta.burst_id == "T071_151216_IW1"
    assert meta.sensing_start == T0
    assert (meta.n_lines, meta.n_samples) == (1497, 21389)
    assert meta.first_valid_line == 19 and meta.last_valid_sample == 20786
    d = meta.doppler
    # the polynomials are in slrt - t0, with t0 = 2 mean / c, and their coefficients are unchanged
    assert d.dc_poly == (-20.0, 1e4, -1e6) and d.dc_t0 == pytest.approx(0.00535)
    assert d.az_fm_poly == (-2310.0, 4e5, -7e7) and d.az_fm_t0 == pytest.approx(0.00534)
    # the polynomial of the file gives the same value as the ISCE3 convention: x = (r - mean) / std
    r = 0.0054 * C / 2
    assert d.centroid(0.0054) == pytest.approx(np.polyval([-1e6, 1e4, -20.0], (r - 0.00535 * C / 2) / (C / 2)))
    assert d.krot == pytest.approx(2 * ORBIT_SPEED * 0.0277 / 0.0554, rel=1e-6)
    assert d.mid_swath_slrt == pytest.approx(0.0053353 + 21389 / 2 / 64345238.0)
    # azimuth pixel spacing on the ground: dt * (speed / orbit radius) * radius of the Earth at the latitude
    expected = DT * ORBIT_SPEED / ORBIT_RADIUS * metadata.geocentric_radius(LATITUDE)
    assert meta.azimuth_pixel_spacing == pytest.approx(expected, rel=1e-6)


def test_read_burst_radar_metadata_rejects_another_polynomial_convention(tmp_path):
    path = tmp_path / "cslc.h5"
    write_cslc(path, T0, "T071_151216_IW1", poly_std=1.0)
    with pytest.raises(ValueError, match="Unexpected polynomial convention"):
        metadata.read_burst_radar_metadata(path)


def test_geocentric_radius():
    assert metadata.geocentric_radius(0) == pytest.approx(metadata.WGS84_A)
    # semi-minor axis at the poles
    assert metadata.geocentric_radius(90) == pytest.approx(metadata.WGS84_A * (1 - metadata.WGS84_F))
    assert metadata.geocentric_radius(-90) == pytest.approx(metadata.geocentric_radius(90))
    # between the two, at 45 degrees (6367489.5 m for the WGS84 ellipsoid)
    assert metadata.geocentric_radius(45) == pytest.approx(6367489.5, abs=1)


def test_ground_azimuth_pixel_spacing_of_a_circular_orbit():
    # position and velocity orthogonal: omega = v / r, so spacing = dt * v / r * R, exactly
    r, v = 7_071_000.0, 7594.0
    spacing = metadata.ground_azimuth_pixel_spacing([r, 0, 0], [0, v, 0], 0.0, DT)
    assert spacing == pytest.approx(DT * v / r * metadata.WGS84_A, rel=1e-12)
    # the orbit plane and the direction do not matter, nor does the sign of the velocity
    tilted = metadata.ground_azimuth_pixel_spacing(
        [0, r * np.cos(0.3), r * np.sin(0.3)], [0, -v * np.sin(0.3), v * np.cos(0.3)], 0.0, DT
    )
    assert tilted == pytest.approx(spacing, rel=1e-12)
    assert metadata.ground_azimuth_pixel_spacing([r, 0, 0], [0, -v, 0], 0.0, DT) == pytest.approx(spacing)
    # a radial velocity component (non circular orbit) does not move the footprint on the ground
    radial = metadata.ground_azimuth_pixel_spacing([r, 0, 0], [50.0, v, 0], 0.0, DT)
    assert radial == pytest.approx(spacing, rel=1e-12)


def test_ground_azimuth_pixel_spacing_of_sentinel1():
    # S-1 at 693 km altitude, 7.59 km/s, scene at 36 degrees: about the 14.1 m of the ESA SLC
    r = metadata.geocentric_radius(36.0) + 693e3
    spacing = metadata.ground_azimuth_pixel_spacing([r, 0, 0], [0, 7594.0, 0], 36.0, 0.0020555563)
    assert 14.0 < spacing < 14.2
    # smaller than the spacing at the speed of the platform, by the ratio R / r
    assert spacing < 7594.0 * 0.0020555563


def test_ambiguity_band():
    # one phase cycle half (pi) at 4800 Hz: 1 / (2 * 4800) s = 0.1042 ms = 0.0507 pixel = 0.713 m
    band = metadata.ambiguity_band(14.065, 4800.0, 0.0020555563)
    assert band == pytest.approx(14.065 * (1 / (2 * 4800.0)) / 0.0020555563)
    assert band == pytest.approx(0.7129, abs=1e-3)
    # the phase of a shift equal to the band is exactly pi
    shift_s = band / 14.065 * 0.0020555563
    assert 2 * np.pi * 4800.0 * shift_s == pytest.approx(np.pi)
    # larger Doppler difference, narrower band; the sign of Delta_f_DC does not matter
    assert metadata.ambiguity_band(14.065, 4900.0, 0.0020555563) < band
    assert metadata.ambiguity_band(14.065, -4800.0, 0.0020555563) == pytest.approx(band)


def test_phase_to_azimuth_offset_is_the_inverse_of_the_ambiguity_band():
    spacing, delta_f, interval = 14.065, 4800.0, 0.0020555563
    # the edge of the ambiguity band is a phase of pi
    pixels, meters = metadata.phase_to_azimuth_offset(np.pi, delta_f, interval, spacing)
    assert meters == pytest.approx(metadata.ambiguity_band(spacing, delta_f, interval))
    assert meters == pytest.approx(pixels * spacing)
    assert metadata.phase_to_azimuth_offset(-np.pi / 2, delta_f, interval, spacing)[1] == pytest.approx(-meters / 2)
    assert metadata.phase_to_azimuth_offset(0.0, delta_f, interval, spacing) == (0.0, 0.0)


def test_overlap_doppler_restricted_to_the_valid_lines_and_samples():
    a = make_meta()
    b = make_meta(start=T0 + timedelta(seconds=2.7565), burst_id="T071_151217_IW1")
    full = metadata.overlap_doppler(a, b)
    valid = metadata.overlap_doppler(a, b, valid_only=True)
    assert len(valid.times) < len(full.times)
    assert len(valid.slrt) == a.last_valid_sample - a.first_valid_sample + 1
    begin, end = metadata.azimuth_overlap_times(a, b, valid_only=True)
    assert valid.times[0] >= begin - 1e-12 and valid.times[-1] <= end + 1e-12


def burst_products_from(tmp_path, dt_second_date=DT, burst_ids=("T071_151216_IW1", "T071_151217_IW1")):
    from phase_discontinuities.burst_products import BurstProducts

    paths = {}
    for k, burst_id in enumerate(("T071_151216_IW1", "T071_151217_IW1")):
        start = T0 + timedelta(seconds=2.7565 * k)
        for d, dt in enumerate((DT, dt_second_date)):
            paths[k, d] = tmp_path / f"b{k}_d{d}.h5"
            write_cslc(paths[k, d], start, burst_ids[k], dt=dt)
    return (
        BurstProducts("T071_151216_IW1", paths[0, 0], paths[0, 1]),
        BurstProducts("T071_151217_IW1", paths[1, 0], paths[1, 1]),
    )


def test_opera_source_metadata_provider(tmp_path):
    from phase_discontinuities.source_metadata import OPERASourceMetadataProvider

    first, second = burst_products_from(tmp_path)
    source = OPERASourceMetadataProvider().source_metadata_from_products(first, second)
    assert source.azimuth_time_interval == pytest.approx(DT)
    assert 4000 < source.delta_f_dc < 6000
    # a rounding difference of the time interval between the products is accepted
    first, second = burst_products_from(tmp_path, dt_second_date=DT * (1 + 1e-12))
    OPERASourceMetadataProvider().source_metadata_from_products(first, second)


def test_opera_source_metadata_provider_rejects_inconsistent_products(tmp_path):
    from phase_discontinuities.source_metadata import OPERASourceMetadataProvider

    first, second = burst_products_from(tmp_path, dt_second_date=DT * 1.01)
    with pytest.raises(ValueError, match="Different azimuth time intervals"):
        OPERASourceMetadataProvider().source_metadata_from_products(first, second)
    first, second = burst_products_from(tmp_path, burst_ids=("T071_151216_IW1", "T071_151218_IW1"))
    with pytest.raises(ValueError, match="do not match the burst ids"):
        OPERASourceMetadataProvider().source_metadata_from_products(first, second)
