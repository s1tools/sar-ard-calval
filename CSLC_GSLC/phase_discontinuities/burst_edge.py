"""
InSAR phase discontinuity at the burst edges of two consecutive bursts, from the four products
(two bursts, two dates): CSLC/GSLC ATBD section 2.2, Table 2.3.

Method (the steps of Table 2.3): find the overlap area O of the bursts on a common grid,
compute the interferogram of each burst on O (Equation 8), the coherence of each interferogram
and the mask Omega of the coherent pixels (checking that it has at least Nmin pixels), the double
difference phase (Equation 9), the weighted average z of the unit complex numbers over Omega and
the phase discontinuity phi_disc = arg(z) (Equation 10), the centered phase (Equation 11) and its
standard deviation sigma_c, optionally the equivalent azimuth misregistration (Equation 12),
and the pass/fail flag: |phi_disc| < phi_max and sigma_c < sigma_c,max.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from numpy.typing import NDArray

from phase_discontinuities import azimuth, overlap
from phase_discontinuities.azimuth import StaticLos
from phase_discontinuities.coherence import coherence
from phase_discontinuities.discontinuity import (
    PhaseDiscontinuity,
    centered_phase,
    circular_std,
    coherent_mask,
    phase_discontinuity,
)
from phase_discontinuities.metadata import SourceMetadata
from phase_discontinuities.source_metadata import SourceMetadataProvider
from phase_discontinuities.burst_products import BurstProducts, acquisition_date
from phase_discontinuities.pair_outputs import pair_directory, params_json
from phase_discontinuities.params import DiscontinuityParams
from phase_discontinuities.plotting import plot_centered_phase, plot_interferograms


@dataclass(frozen=True)
class OverlapAnalysis:
    """Images and masks of the analysis, on the overlap grid."""

    overlap: overlap.Overlap
    images: dict[tuple[int, int], NDArray[np.complex64]]
    """(burst index, date index) -> complex image, NaN outside of the overlap."""
    ifgs: list[NDArray[np.complex64]]
    """Interferogram of each burst (Equation 8)."""
    double_difference: NDArray[np.complex64]
    coherences: list[NDArray[np.float32]]
    omega: NDArray[np.bool_]
    result: PhaseDiscontinuity
    """phi_disc, z, N (without the optional fields)."""
    centered: NDArray[np.float32]
    sigma_c: float


def analyze_overlap(
    slcs: list[tuple[NDArray, NDArray]],
    transforms: list[Affine],
    params: DiscontinuityParams,
) -> OverlapAnalysis:
    """
    Steps of Table 2.3 on arrays: slcs[b] = (image of date 1, image of date 2) of burst b
    (complex, NaN where there is no data: the data masks are derived from this NaN mask), on
    the grids transforms[b] (same CRS and pixel size, related by whole pixel translations).
    The first burst is b and the second is b+1 of the ATBD.
    """
    if len(slcs) != 2 or len(transforms) != 2:
        raise ValueError("Two bursts are needed")
    # data mask of each burst: valid at both dates (edge mask of the pair)
    edge_masks = [np.isfinite(a) & np.isfinite(b) for a, b in slcs]
    found = overlap.find_overlap(transforms, edge_masks)

    images = {}
    for b, burst_mask in enumerate(found.burst_masks):
        for d in range(2):
            image = np.full(found.grid.shape, np.nan + 0j, dtype=np.complex64)
            image[found.mask] = slcs[b][d][burst_mask]
            images[b, d] = image

    # Equation 8: interferogram of each burst, date 1 times the conjugate of date 2 (so that the
    # azimuth offset of Equation 12 is the one of date 2 with respect to date 1, as the
    # coregistration: a date 2 delayed by tau in azimuth gives a phase +2 pi f tau); Equation 9:
    # double difference
    ifgs = [images[b, 0] * np.conj(images[b, 1]) for b in range(2)]
    double_difference = ifgs[0] * np.conj(ifgs[1])

    coherences = [coherence(images[b, 0], images[b, 1], params.coher_win) for b in range(2)]
    omega = coherent_mask(coherences[0], coherences[1], params.coher_min)
    result = phase_discontinuity(double_difference, omega, coherences[0], coherences[1], params)
    centered, sigma_c = centered_phase(double_difference, omega, result.z)
    return OverlapAnalysis(
        found, images, ifgs, double_difference, coherences, omega, result, centered, sigma_c
    )


def passes(result: PhaseDiscontinuity, sigma_c: float, params: DiscontinuityParams) -> bool:
    """Test of the ATBD: valid estimate, |phi_disc| < phi_max and sigma_c < sigma_c,max."""
    return bool(
        result.valid
        and abs(result.phi_disc) < params.discontinuity_bias_max
        and sigma_c < params.discontinuity_std_max
    )


def dealias_offset(offset_m: float, prediction_m: float, band_m: float) -> tuple[float, int]:
    """
    Offset from the phase discontinuity (Equation 12), known modulo 2 * band (the phase is wrapped
    to (-pi, pi]), moved to the branch closest to a prediction (the coregistration):
    offset + 2 * band * k with k = round((prediction - offset) / (2 * band)). Returns the offset
    and k, the number of cycles added (0 if the offset is already the closest to the prediction).
    The result is within one band of the prediction, whatever the size of the offset.
    """
    cycles = int(np.round((prediction_m - offset_m) / (2 * band_m)))
    return offset_m + 2 * band_m * cycles, cycles


def compare_with_karios(
    phi_disc: float,
    source_metadata: SourceMetadata,
    karios_offsets_m: dict[str, float],
) -> tuple[float, float, pd.DataFrame, int]:
    """
    Equivalent azimuth offset of phi_disc (Equation 12) and its comparison with the offsets of
    the coregistration (KARIOS). karios_offsets_m: burst id -> azimuth offset of date 2 with
    respect to date 1, in meters, positive towards the flight direction: the same convention as
    the offset of the phase discontinuity (Equation 12), computed with interferograms of date 1
    times the conjugate of date 2.
    The offset of the phase is ambiguous (modulo 2 * ambiguity band): it is moved to the branch
    closest to the mean KARIOS offset of the bursts (dealias_offset), so that the offsets of the
    KARIOS need to be within one band of the true offset, not the true offset within the band.
    Returns (pixels, meters, table, cycles): the de-aliased offset, the table with a row per burst
    and the mean of the bursts, and the number of cycles (2 * band) added to the offset.
    """
    _, wrapped_m = source_metadata.phase_to_azimuth_offset(phi_disc)
    karios = dict(karios_offsets_m)  # date 2 with respect to date 1
    karios["mean of the bursts"] = float(np.mean(list(karios.values())))
    offset_m, cycles = dealias_offset(
        wrapped_m, karios["mean of the bursts"], source_metadata.ambiguity_band()
    )
    table = pd.DataFrame(
        {
            "karios_m": karios,
            "phase_discontinuity_m": offset_m,
            "difference_m": {k: offset_m - v for k, v in karios.items()},
        }
    )
    table["difference_px"] = table.difference_m / source_metadata.azimuth_pixel_spacing
    table["difference_pct_of_band"] = table.difference_m / source_metadata.ambiguity_band() * 100
    table.index.name = "burst"
    return offset_m / source_metadata.azimuth_pixel_spacing, offset_m, table, cycles


def karios_azimuth_offsets(
    offsets_xy_m: dict[str, tuple[float, float]], static_los: dict[str, StaticLos]
) -> pd.DataFrame:
    """
    Offsets along the azimuth (flight) direction, in meters, from the offsets in (east, north)
    meters of date 2 with respect to date 1 of each burst (estimated by the coregistration):
    projection on the mean azimuth direction of the burst, orthogonal to the horizontal line of
    sight of its static layers (azimuth.azimuth_directions). One row per burst.
    """
    rows = {}
    for burst_id, (east, north) in offsets_xy_m.items():
        los = static_los[burst_id]
        a_east, a_north = azimuth.azimuth_directions(
            los.los_east, los.los_north, los.orbit_pass_direction, los.look_direction
        )
        direction = azimuth.mean_azimuth_direction(a_east, a_north)
        rows[burst_id] = {
            "east_m": east,
            "north_m": north,
            "azimuth_m": float(azimuth.project(east, north, direction)),
        }
    table = pd.DataFrame(rows).T
    table.index.name = "burst"
    return table


def _read_burst(products: BurstProducts, polarization: str):
    """Complex images of the two dates and georeferencing (transform, crs) of a burst."""
    images, georeferencing = [], set()
    for path in (products.date1, products.date2):
        with rasterio.open(f'NETCDF:"{path}"://data/{polarization}', "r") as src:
            images.append(src.read(1))
            georeferencing.add((src.transform, src.crs, src.shape))
    if len(georeferencing) != 1:
        raise ValueError(f"{products.burst_id}: the two dates are not on the same grid")
    transform, crs, shape = georeferencing.pop()
    return images, transform, crs, shape


def estimate_phase_discontinuity(
    burst1_paths: BurstProducts,
    burst2_paths: BurstProducts,
    params: DiscontinuityParams,
    output_dir: Path,
    karios_offsets_xy_m: dict[str, tuple[float, float]] | None = None,
    static_los: dict[str, StaticLos] | None = None,
    source_metadata_provider: SourceMetadataProvider | None = None,
    polarization: str = "VV",
    save_rasters: bool = False,
    show: bool = False,
) -> PhaseDiscontinuity:
    """
    Phase discontinuity between two consecutive bursts of the same swath (burst1: b, burst2: b+1)
    from their products at two dates (Table 2.3 of the CSLC/GSLC ATBD, see the module docstring).

    Inputs: the paths of the four products (CSLC-S1 .h5 files, one polarization). The data masks
    are not an input: they are derived from the NaN mask of the complex backscatter (NaN where
    there is no data). The parameters and thresholds are in `params`.

    Optional, to convert the phase discontinuity into an azimuth misregistration (Equation 12)
    and compare it with the coregistration:
    - karios_offsets_xy_m: burst id -> (east, north) offset in meters of date 2 with respect to
      date 1, estimated by the coregistration (KARIOS), and static_los: burst id -> StaticLos
      (line of sight of the static layers, on the grid of the products). The offsets are
      projected on the azimuth direction. The azimuth offset of the phase discontinuity
      (Equation 12, known modulo 2 ambiguity bands, Equation 13) is moved to the branch closest to
      the mean KARIOS offset (dealias_offset) and compared with the offsets of KARIOS.
    - source_metadata_provider: gives the Delta_f_ovl, azimuth time interval and pixel spacing of
      the source product from the products (e.g. OPERASourceMetadataProvider for the CSLC-S1
      metadata), to compute the ambiguity band and convert the phase discontinuity. It is
      needed with karios_offsets_xy_m; without them, the conversion is done without checking
      the ambiguity band.

    Writes in output_dir / "<date1>_<date2>": statistics.csv (phase discontinuity, sigma_c, N,
    pass/fail, ...), coherence_statistics.csv, karios_azimuth_offsets.csv, karios_comparison.csv, source_metadata.csv (if computed),
    parameters.json, the figures centered_phase.png and interferograms.png, and with
    save_rasters the GeoTIFFs of the images on the overlap grid.

    Returns a PhaseDiscontinuity with the centered phase on the overlap grid, sigma_c and the
    pass/fail flag, and, if computed, the azimuth offset and its comparison with KARIOS.
    """
    date1, date2 = acquisition_date(burst1_paths.date1), acquisition_date(burst1_paths.date2)
    if (acquisition_date(burst2_paths.date1), acquisition_date(burst2_paths.date2)) != (date1, date2):
        raise ValueError("The two bursts must be acquired at the same two dates")
    burst_ids = {burst1_paths.burst_id, burst2_paths.burst_id}
    if karios_offsets_xy_m is not None:
        if source_metadata_provider is None:
            raise ValueError("source_metadata_provider is needed to check the KARIOS offsets against the band")
        if set(karios_offsets_xy_m) != burst_ids:
            raise ValueError("One KARIOS offset per burst id is needed")
        if static_los is None or not burst_ids <= set(static_los):
            raise ValueError("static_los is needed to project the KARIOS offsets on the azimuth direction")
    pair_dir = pair_directory(output_dir, date1, date2)
    pair_dir.mkdir(parents=True, exist_ok=True)
    bursts = [burst1_paths, burst2_paths]

    slcs, transforms, crs_list = [], [], []
    for burst in bursts:
        images, transform, crs, shape = _read_burst(burst, polarization)
        if static_los is not None and burst.burst_id in static_los:
            los = static_los[burst.burst_id]
            # the grids are built differently (pixel centers of the static product, geotransform
            # of the CSLC): compare up to rounding
            if not los.transform.almost_equals(transform, precision=1e-6) or los.los_east.shape != shape:
                raise ValueError(f"{burst.burst_id}: the static layers are not on the grid of the products")
        slcs.append(tuple(images))
        transforms.append(transform)
        crs_list.append(crs)
    if crs_list[0] != crs_list[1]:
        raise ValueError(f"The bursts do not have the same CRS: {crs_list}")

    analysis = analyze_overlap(slcs, transforms, params)
    del slcs
    found, result = analysis.overlap, analysis.result
    sigma_c = analysis.sigma_c
    passed = passes(result, sigma_c, params)

    # optional: conversion to an azimuth misregistration, compared with KARIOS
    offset_px = offset_m = band_m = comparison = karios_azimuth = within_band = None
    cycles = bursts_agree = None
    note = ""
    source_metadata = None
    if source_metadata_provider is not None:
        source_metadata = source_metadata_provider.source_metadata_from_products(
            burst1_paths, burst2_paths
        )
        band_m = source_metadata.ambiguity_band()
        if karios_offsets_xy_m is None:
            offset_px, offset_m = source_metadata.phase_to_azimuth_offset(result.phi_disc)
            note = "ambiguity band not verified (no KARIOS offsets)"
        else:
            karios_azimuth = karios_azimuth_offsets(karios_offsets_xy_m, static_los)
            karios_azimuth["within_band"] = karios_azimuth.azimuth_m.abs() < band_m
            within_band = bool(karios_azimuth.within_band.all())
            # the offset of the phase is moved to the branch closest to KARIOS: the pair is not
            # excluded if the offset is out of the band, but the KARIOS offsets of the two bursts
            # must agree within the band for the branch to be reliable
            bursts_agree = bool(np.ptp(karios_azimuth.azimuth_m) < band_m)
            offset_px, offset_m, comparison, cycles = compare_with_karios(
                result.phi_disc, source_metadata, karios_azimuth.azimuth_m.to_dict()
            )
            if cycles:
                note = f"offset of the phase moved by {cycles} cycle(s) of 2 bands towards KARIOS"
            if not bursts_agree:
                note = (note + "; " if note else "") + (
                    "KARIOS offsets of the bursts differ by more than the band: branch unreliable"
                )

    full = dataclasses.replace(
        result,
        centered_phase=analysis.centered,
        sigma_c=sigma_c,
        passed=passed,
        azimuth_offset_px=offset_px,
        azimuth_offset_m=offset_m,
        ambiguity_band_m=band_m,
        karios_comparison=comparison,
        within_band=within_band,
        ambiguity_cycles=cycles,
        karios_bursts_agree=bursts_agree,
        source_metadata=source_metadata,
    )

    # --- outputs
    pixel_aspect = abs(found.grid.transform.e / found.grid.transform.a)
    names = [b.burst_id for b in bursts]
    plot_centered_phase(
        analysis.centered, analysis.omega, pixel_aspect,
        f"{date1} / {date2}: centered phase on $\\Omega$\n"
        f"$\\varphi_{{disc}}$ = {result.phi_disc:.3f} rad, $\\sigma_c$ = {sigma_c:.3f} rad, "
        f"N = {result.n_pixels}",
        sigma_c, params.discontinuity_std_max, pair_dir / "centered_phase.png", show,
    )
    plot_interferograms(
        [
            (f"{date1} / {date2}: interferogram {names[0]}", analysis.ifgs[0]),
            (f"{date1} / {date2}: interferogram {names[1]}", analysis.ifgs[1]),
            (f"{date1} / {date2}: double difference", analysis.double_difference),
        ],
        [(f"coherence {names[0]}", analysis.coherences[0]), (f"coherence {names[1]}", analysis.coherences[1])],
        analysis.omega, found.mask, pixel_aspect,
        f"mask $\\Omega$ (coherence > {params.coher_min})",
        pair_dir / "interferograms.png", show,
    )

    n_overlap = int(found.mask.sum())
    row = {
        "burst1": names[0], "burst2": names[1], "date1": date1, "date2": date2,
        "n_overlap": n_overlap,
        "n_omega": result.n_pixels,
        "omega_fraction": result.n_pixels / n_overlap,
        "n_min_ok": result.valid,
        "phi_disc_rad": result.phi_disc,
        "z_abs": result.z_abs,
        "sigma_c_rad": sigma_c,
        "sigma_circ_rad": circular_std(result.z_abs) if result.n_pixels else float("nan"),
        "bias_ok": abs(result.phi_disc) < params.discontinuity_bias_max,
        "std_ok": sigma_c < params.discontinuity_std_max,
        "passed": passed,
        "azimuth_offset_px": offset_px,
        "azimuth_offset_m": offset_m,
        "ambiguity_band_m": band_m,
        "within_band": within_band,
        "offset_of": "date 2 with respect to date 1",
        "ambiguity_cycles": cycles,
        "karios_bursts_agree": bursts_agree,
        "note": note,
    }
    pd.DataFrame([row]).to_csv(pair_dir / "statistics.csv", index=False)
    pd.DataFrame(
        {
            names[b]: pd.Series(analysis.coherences[b][found.mask]).describe(
                percentiles=[0.1, 0.5, 0.9]
            )
            for b in range(2)
        }
    ).T.to_csv(pair_dir / "coherence_statistics.csv", index_label="burst")
    if karios_azimuth is not None:
        karios_azimuth.to_csv(pair_dir / "karios_azimuth_offsets.csv")
    if comparison is not None:
        comparison.to_csv(pair_dir / "karios_comparison.csv")
    else:  # not left from a previous run with other KARIOS offsets
        (pair_dir / "karios_comparison.csv").unlink(missing_ok=True)
    if source_metadata is not None:
        pd.DataFrame([dataclasses.asdict(source_metadata)]).to_csv(
            pair_dir / "source_metadata.csv", index=False
        )
    (pair_dir / "parameters.json").write_text(params_json(params))

    if save_rasters:
        profile = dict(
            driver="GTiff", height=found.grid.shape[0], width=found.grid.shape[1], count=1,
            crs=crs_list[0], transform=found.grid.transform, compress="deflate",
        )

        def write(name: str, array: NDArray, dtype: str, **kwargs) -> None:
            with rasterio.open(pair_dir / name, "w", dtype=dtype, **profile, **kwargs) as dst:
                dst.write(array, 1)

        for (b, d), image in analysis.images.items():
            write(f"slc_{names[b]}_date{d + 1}.tif", image, "complex64")
        for b in range(2):
            write(f"ifg_{names[b]}.tif", analysis.ifgs[b], "complex64")
            write(f"coherence_{names[b]}.tif", analysis.coherences[b], "float32", nodata=np.nan)
        write("ifg_double_difference.tif", analysis.double_difference, "complex64")
        write("omega.tif", analysis.omega.astype(np.uint8), "uint8")
        write("overlap_mask.tif", found.mask.astype(np.uint8), "uint8")
        write("centered_phase.tif", analysis.centered, "float32", nodata=np.nan)
    return full
