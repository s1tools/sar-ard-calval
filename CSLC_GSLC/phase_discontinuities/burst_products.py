"""The products of a burst at the two dates of a pair."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BurstProducts:
    """The products of a burst at the two dates of the pair (CSLC-S1 .h5 files)."""

    burst_id: str
    """E.g. T071_151216_IW1."""
    date1: Path
    """Product of the first date."""
    date2: Path
    """Product of the second date."""


def acquisition_date(product: Path) -> str:
    """Acquisition date (YYYY-MM-DD) in the name of an OPERA product (..._YYYYMMDDTHHMMSSZ_...)."""
    match = re.search(r"_(\d{4})(\d{2})(\d{2})T\d{6}Z_", Path(product).name)
    if match is None:
        raise ValueError(f"No acquisition date in the name of {product}")
    return "-".join(match.groups())


def satellite(product: Path) -> str:
    """Satellite (S1A, S1B, S1C, S1D) in the name of an OPERA product (..._S1D_VV_...)."""
    match = re.search(r"_(S1[A-Z])_", Path(product).name)
    if match is None:
        raise ValueError(f"No satellite in the name of {product}")
    return match.group(1)
