from pathlib import Path

import numpy as np
import pytest
from affine import Affine

from phase_discontinuities import burst_edge
from phase_discontinuities.discontinuity import PhaseDiscontinuity
from phase_discontinuities.metadata import SourceMetadata
from phase_discontinuities.params import DiscontinuityParams

PARAMS = DiscontinuityParams(coher_min=0.7, coher_win=(5, 5), n_min=100)
# Delta_f = 4800 Hz, 2.0556 ms, 14.0645 m: phase pi <-> 0.7127 m
SOURCE = SourceMetadata(4800.0, 0.0020556, 14.0645)


def two_bursts(phi, theta=0.4, seed=0):
    """Burst a: rows 0-39, burst b: rows 20-59 of a scene of 60 rows (same ground pixels in the
    overlap, rows 20-39). The interferogram of b (date 1 times conj(date 2)) has the extra phase -phi: D = exp(+j phi)."""
    rng = np.random.default_rng(seed)
    scene = np.exp(1j * rng.uniform(-np.pi, np.pi, (60, 80))).astype(np.complex64)
    slc_a = (scene[:40], (scene[:40] * np.exp(1j * theta)).astype(np.complex64))
    slc_b = (scene[20:], (scene[20:] * np.exp(1j * (theta + phi))).astype(np.complex64))
    # nodata (NaN) border in burst a
    for image in slc_a:
        image[:, :3] = np.nan
    transforms = [Affine(5, 0, 1000, 0, -10, 5000), Affine(5, 0, 1000, 0, -10, 5000 - 10 * 20)]
    return [slc_a, slc_b], transforms


def test_phase_discontinuity_is_recovered():
    slcs, transforms = two_bursts(phi=0.05)
    analysis = burst_edge.analyze_overlap(slcs, transforms, PARAMS)
    assert analysis.overlap.mask.shape == (20, 77)  # rows 20-39, columns 3-79
    assert analysis.result.phi_disc == pytest.approx(0.05, abs=1e-4)
    assert analysis.result.n_pixels == analysis.omega.sum() > 1000
    assert analysis.sigma_c == pytest.approx(0, abs=1e-3)
    assert burst_edge.passes(analysis.result, analysis.sigma_c, PARAMS)


def test_large_discontinuity_fails():
    slcs, transforms = two_bursts(phi=1.0)  # above phi_max = pi / 5
    analysis = burst_edge.analyze_overlap(slcs, transforms, PARAMS)
    assert analysis.result.phi_disc == pytest.approx(1.0, abs=1e-4)
    assert not burst_edge.passes(analysis.result, analysis.sigma_c, PARAMS)


def test_too_few_coherent_pixels_fails():
    slcs, transforms = two_bursts(phi=0.0)
    params = DiscontinuityParams(coher_min=0.7, coher_win=(5, 5), n_min=10_000)
    analysis = burst_edge.analyze_overlap(slcs, transforms, params)
    assert not analysis.result.valid
    assert not burst_edge.passes(analysis.result, analysis.sigma_c, params)


def test_compare_with_karios_converts_and_compares():
    # a phase of pi/2 is a quarter of the ambiguity band of the azimuth offset
    band = SOURCE.ambiguity_band()
    offset_px, offset_m, table, cycles = burst_edge.compare_with_karios(
        np.pi / 2, SOURCE, {"b1": band / 4, "b2": band / 4 + 0.01}
    )
    assert offset_m == pytest.approx(band / 2)
    assert cycles == 0
    assert offset_px == pytest.approx(offset_m / SOURCE.azimuth_pixel_spacing)
    # KARIOS: offsets of date 2 with respect to date 1, same convention as the phase
    assert table.loc["b1", "karios_m"] == pytest.approx(band / 4)
    assert table.loc["b1", "difference_m"] == pytest.approx(band / 4)
    assert table.loc["mean of the bursts", "karios_m"] == pytest.approx(band / 4 + 0.005)
    assert table.loc["b1", "difference_pct_of_band"] == pytest.approx(25)


def test_dealias_offset_moves_to_the_branch_closest_to_the_prediction():
    band = SOURCE.ambiguity_band()
    # a true offset of 1.2 bands is seen as -0.8 band (phase wrapped): KARIOS gives the branch
    offset, cycles = burst_edge.dealias_offset(-0.8 * band, 1.1 * band, band)
    assert offset == pytest.approx(1.2 * band) and cycles == 1
    offset, cycles = burst_edge.dealias_offset(0.8 * band, -1.1 * band, band)
    assert offset == pytest.approx(-1.2 * band) and cycles == -1
    # within the band: unchanged
    assert burst_edge.dealias_offset(0.3 * band, 0.35 * band, band) == (pytest.approx(0.3 * band), 0)


def test_compare_with_karios_dealiases_an_offset_out_of_the_band():
    band = SOURCE.ambiguity_band()
    # true offset of date 2 wrt date 1: 1.2 bands, phase of -0.8 pi
    offset_px, offset_m, table, cycles = burst_edge.compare_with_karios(
        -0.8 * np.pi, SOURCE, {"b1": 1.15 * band, "b2": 1.25 * band}
    )
    assert cycles == 1
    assert offset_m == pytest.approx(1.2 * band)
    assert table.loc["mean of the bursts", "difference_m"] == pytest.approx(0, abs=1e-9)


def test_acquisition_date():
    name = Path("OPERA_L2_CSLC-S1_T071-151216-IW1_20260803T135124Z_20261010T180147Z_S1D_VV_v1.1.h5")
    assert burst_edge.acquisition_date(name) == "2026-08-03"
    with pytest.raises(ValueError):
        burst_edge.acquisition_date(Path("file.h5"))


def test_phase_discontinuity_result_is_extensible():
    result = PhaseDiscontinuity(z=1 + 0j, phi_disc=0.0, z_abs=1.0, n_pixels=1, valid=True)
    assert result.centered_phase is None and result.passed is None


def static(look="Right", orbit="Descending"):
    from phase_discontinuities.azimuth import StaticLos

    # LOS of a descending, right-looking track (sensor east and slightly south of the target)
    los_east = np.full((4, 4), 0.55)
    los_north = np.full((4, 4), -0.10)
    return StaticLos(los_east, los_north, Affine(5, 0, 0, 0, -10, 0), orbit, look)


def test_karios_azimuth_offsets_projects_on_the_flight_direction():
    table = burst_edge.karios_azimuth_offsets(
        {"b1": (-0.3, -0.1), "b2": (0.0, 0.0)}, {"b1": static(), "b2": static()}
    )
    assert table.loc["b2", "azimuth_m"] == 0
    # flight towards the south-west: a offset to the west and to the south is positive
    assert table.loc["b1", "azimuth_m"] > 0
    norm = np.hypot(0.55, -0.10)
    direction = np.array([-0.10, -0.55]) / norm  # (a_east, a_north) = (g_N, -g_E)
    assert table.loc["b1", "azimuth_m"] == pytest.approx(-0.3 * direction[0] - 0.1 * direction[1])


def test_source_metadata_provider_is_abstract():
    from phase_discontinuities.source_metadata import (
        OPERASourceMetadataProvider,
        SourceMetadataProvider,
    )

    with pytest.raises(TypeError):
        SourceMetadataProvider()
    assert issubclass(OPERASourceMetadataProvider, SourceMetadataProvider)
    OPERASourceMetadataProvider()  # concrete

    class Fixed(SourceMetadataProvider):
        def source_metadata_from_products(self, burst1_paths, burst2_paths):
            return SOURCE

    assert Fixed().source_metadata_from_products(None, None) is SOURCE


def test_karios_offsets_need_a_provider(tmp_path):
    products = burst_edge.BurstProducts("b1", Path("x_20260803T000000Z_.h5"), Path("x_20260809T000000Z_.h5"))
    other = burst_edge.BurstProducts("b2", products.date1, products.date2)
    with pytest.raises(ValueError, match="source_metadata_provider"):
        burst_edge.estimate_phase_discontinuity(
            products, other, PARAMS, tmp_path,
            karios_offsets_xy_m={"b1": (0.0, 0.0), "b2": (0.0, 0.0)},
            static_los={"b1": static(), "b2": static()},
        )
