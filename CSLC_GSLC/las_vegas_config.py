"""
Configurations shared by the two drivers of the Las Vegas study: coreg_gslc_karios_las_vegas.py
(products, coregistration with KARIOS) and discontinuity_gslc_las_vegas.py (phase
discontinuities, which reads the outputs of the first one). The folders of the outputs of the
first driver depend on these values (the folder of an inversion is identified by a hash of the
graph parameters), so both drivers must use the same configuration.

Two configurations, one per pair of satellites (one dataset each, own base folder):

- "S1C-S1D-2026": August to October 2026, Sentinel-1C and 1D (the study of the test report);
- "S1A-S1B-2020": January to June 2020, Sentinel-1A and 1B.

The drivers use the configuration `config` of this module: ACTIVE, or the one named by the
environment variable LAS_VEGAS_CONFIG (e.g. LAS_VEGAS_CONFIG=S1A-S1B-2020 python
discontinuity_gslc_las_vegas.py).
"""

import os
from dataclasses import dataclass
from pathlib import Path

from coregistration.inversion import L1LinprogEstimator
from coregistration.params import RedundantGraphParams

# Configuration used by the drivers when LAS_VEGAS_CONFIG is not set
ACTIVE = "S1C-S1D-2026"

SITE = "Las Vegas"
# Two consecutive bursts of the same swath, the first one is the first in time
BURST_IDS = ["T071_151216_IW1", "T071_151217_IW1"]
_OPERA_PATH = Path("~/userfiles/projects/gencp_sar/opera").expanduser()


@dataclass(frozen=True)
class LasVegasConfig:
    """Paths, period and graph of the coregistration of one dataset (names as constants)."""

    NAME: str
    SITE: str
    BURST_IDS: list[str]
    BASE_PATH: Path
    START: str
    END: str
    POLARIZATION: str  # of the products (CSLC-S1 products have a single polarization)
    GRAPH_PARAMS: RedundantGraphParams  # redundant graph: each product is connected to its K next neighbors

    @property
    def INPUT_DATA_PATH(self) -> Path:
        return self.BASE_PATH / "input_data"


# The drivers are resumable: the pairs already done are kept when the period is extended.
CONFIGS = {
    # study period of the test report: 2026-08-01 to 2026-10-31
    "S1C-S1D-2026": LasVegasConfig(
        NAME="S1C-S1D-2026",
        SITE=SITE,
        BURST_IDS=BURST_IDS,
        BASE_PATH=_OPERA_PATH / "gencp_opera_coreg_las_vegas_s1c_s1d_2026",
        START="2026-08-01T00:00:00Z",
        END="2026-10-31T23:59:59Z",
        POLARIZATION="VV",
        GRAPH_PARAMS=RedundantGraphParams(
            K=3,
            reference_index=0,
            estimator=L1LinprogEstimator(),
            weighting="Inverse_Std",
            inversion_scope="block",
            block_size=100
        ),
    ),
    # first half of 2020
    "S1A-S1B-2020": LasVegasConfig(
        NAME="S1A-S1B-2020",
        SITE=SITE,
        BURST_IDS=BURST_IDS,
        BASE_PATH=_OPERA_PATH / "gencp_opera_coreg_las_vegas_s1a_s1b_2020",
        START="2020-01-01T00:00:00Z",
        END="2020-06-30T23:59:59Z",
        POLARIZATION="VV",
        GRAPH_PARAMS=RedundantGraphParams(
            K=3,
            reference_index=0,
            estimator=L1LinprogEstimator(),
            weighting="Inverse_Std",
            inversion_scope="block",
            block_size=100
        ),
    ),
}

config = CONFIGS[os.environ.get("LAS_VEGAS_CONFIG", ACTIVE)]
