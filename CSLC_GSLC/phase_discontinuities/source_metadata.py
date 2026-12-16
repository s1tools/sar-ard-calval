"""Source metadata (Delta_f_ovl, azimuth time interval, azimuth pixel spacing) of the products."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from phase_discontinuities import metadata
from phase_discontinuities.burst_products import BurstProducts
from phase_discontinuities.metadata import SourceMetadata


class SourceMetadataProvider(ABC):
    """Gives the metadata of the source product needed to convert a phase discontinuity into an
    azimuth misregistration, from the products of two consecutive bursts (one implementation
    per product type: the metadata are not stored in the same way in CSLC and GSLC products)."""

    @abstractmethod
    def source_metadata_from_products(
        self, burst1_paths: BurstProducts, burst2_paths: BurstProducts
    ) -> SourceMetadata:
        """SourceMetadata of the four products (burst b and b+1, dates 1 and 2)."""


class OPERASourceMetadataProvider(SourceMetadataProvider):
    """Source metadata read from the CSLC-S1 metadata of OPERA products."""

    def source_metadata_from_products(
        self, burst1_paths: BurstProducts, burst2_paths: BurstProducts
    ) -> SourceMetadata:
        """
        Metadata of the source product from the CSLC-S1 metadata of the four products: Delta_f_ovl =
        f_DC(burst1) - f_DC(burst2) averaged on their azimuth overlap and on the two dates, azimuth
        time interval and ground azimuth pixel spacing.
        """
        delta_f, intervals, spacings = [], [], []
        for path1, path2 in ((burst1_paths.date1, burst2_paths.date1), (burst1_paths.date2, burst2_paths.date2)):
            first, second = (metadata.read_burst_radar_metadata(p) for p in (path1, path2))
            if (first.burst_id, second.burst_id) != (burst1_paths.burst_id, burst2_paths.burst_id):
                raise ValueError(
                    f"The products {path1.name}, {path2.name} do not match the burst ids "
                    f"{burst1_paths.burst_id}, {burst2_paths.burst_id}"
                )
            # only the valid lines and samples: the geocoded products have no data elsewhere
            delta_f.append(metadata.overlap_doppler(first, second, valid_only=True).delta_f.mean())
            intervals += [first.azimuth_time_interval, second.azimuth_time_interval]
            spacings += [first.azimuth_pixel_spacing, second.azimuth_pixel_spacing]
        if not np.allclose(intervals, intervals[0], rtol=1e-9, atol=0):
            raise ValueError(f"Different azimuth time intervals: {sorted(set(intervals))}")
        return SourceMetadata(
            delta_f_dc=float(np.mean(delta_f)),
            azimuth_time_interval=float(np.mean(intervals)),
            azimuth_pixel_spacing=float(np.mean(spacings)),
        )
