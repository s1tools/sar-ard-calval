"""Search, download and read the OPERA GSLC (CSLC-S1) products."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import asf_search

from coregistration.graph import Node
from coregistration.params import GSLCProductInputPath, opera_cslc_product_path


def search_products(
    burst_ids: list[str],
    start: str,
    end: str,
    max_results: int = 250,
) -> asf_search.ASFSearchResults:
    """
    Search the OPERA-S1 CSLC products of the given burst ids between start and end
    (ISO 8601 UTC strings), with asf_search.
    """
    opts = asf_search.ASFSearchOptions(
        **{
            "maxResults": max_results,
            "processingLevel": ["CSLC"],
            "start": start,
            "end": end,
            "dataset": ["OPERA-S1"],
            "operaBurstID": burst_ids,
        }
    )
    return asf_search.search(opts=opts)


def product_burst_id(product_id: str) -> str:
    """Burst id of a product id: OPERA_L2_CSLC-S1_T071-151216-IW1_... -> T071_151216_IW1."""
    return product_id.split("_")[3].replace("-", "_")


def product_production_time(result) -> str:
    """Production time of a product (sortable string), from its id:
    OPERA_L2_CSLC-S1_<burst>_<acquisition>_<production>_<sensor>_<pol>_<version>."""
    return result.properties["fileID"].split("_")[5]


def select_products(
    results: asf_search.ASFSearchResults,
    burst_ids: list[str],
) -> list:
    """
    Select the products to process, in two steps:
    1. Keep one product per burst, date and polarization: the latest production time (the
       products can be reprocessed, so a date can have several versions).
    2. Keep the dates (UTC acquisition day) with all the bursts of burst_ids. The bursts
       of one acquisition start a few seconds apart, so the dates are compared, not the
       exact times. The pipeline then runs on the same dates for all the bursts.
    Prints the dropped versions and dates. Returns the selected results sorted by date
    and burst.
    """
    latest = {}
    for r in results:
        props = r.properties
        key = (
            product_burst_id(props["fileID"]),
            props["startTime"][:10],
            tuple(props["polarization"]),
        )
        if key in latest:
            print(f"Several versions of {key}: keeping the latest production time")
        if key not in latest or product_production_time(r) > product_production_time(latest[key]):
            latest[key] = r

    dates_per_burst = defaultdict(set)
    for burst, date, _ in latest:
        dates_per_burst[burst].add(date)
    missing_burst_ids = [b for b in burst_ids if b not in dates_per_burst]
    assert not missing_burst_ids, f"No product found for the bursts {missing_burst_ids}"
    common_dates = set.intersection(*(dates_per_burst[b] for b in burst_ids))
    for date in sorted(set.union(*dates_per_burst.values()) - common_dates):
        missing = [b for b in burst_ids if date not in dates_per_burst[b]]
        print(f"Date {date} dropped: no product for {missing}")

    selected = sorted(
        (r for (_, date, _), r in latest.items() if date in common_dates),
        key=lambda r: (r.properties["startTime"][:10], product_burst_id(r.properties["fileID"])),
    )
    print(f"{len(common_dates)} dates with all the bursts, {len(selected)} products")
    return selected


def search_static_products(burst_ids: list[str]) -> asf_search.ASFSearchResults:
    """
    Search the OPERA-S1 CSLC-STATIC products (static layers: line-of-sight unit vector,
    local incidence angle, layover and shadow mask) of the given burst ids. There is one
    product per burst (and validity start date), not one per acquisition date.
    """
    opts = asf_search.ASFSearchOptions(
        **{
            "maxResults": 250,
            "processingLevel": ["CSLC-STATIC"],
            "dataset": ["OPERA-S1"],
            "operaBurstID": burst_ids,
        }
    )
    return asf_search.search(opts=opts)


def static_product_path(input_data_path: Path, static_results, burst_id: str) -> Path:
    """
    Path of the static product of the burst burst_id (downloaded in input_data_path, like
    the CSLC products). There must be exactly one: the static layers are valid for all the
    acquisitions, so a second version (another validity start date) must be handled
    explicitly.
    """
    found = [
        r for r in static_results if product_burst_id(r.properties["fileID"]) == burst_id
    ]
    assert len(found) == 1, (
        f"Expected one static product for the burst {burst_id}, got "
        f"{[r.properties['fileID'] for r in found]}"
    )
    props = found[0].properties
    path = input_data_path / props["fileID"] / props["fileName"]
    assert path.exists(), f"{path} is not downloaded"
    return path


def find_cslc_product(input_data_path: Path, burst_id: str, acquisition_date: date) -> Path:
    """
    Path of the downloaded CSLC product (.h5) of the burst burst_id acquired on
    acquisition_date (UTC day), in input_data_path / fileID / fileID.h5. Exactly one must exist.
    """
    pattern = (
        f"OPERA_L2_CSLC-S1_{burst_id.replace('_', '-')}_{acquisition_date:%Y%m%d}T*/*.h5"
    )
    found = sorted(input_data_path.glob(pattern))
    assert len(found) == 1, (
        f"Expected one CSLC product of {burst_id} on {acquisition_date}, got {len(found)}"
    )
    return found[0]


def download_products(results: asf_search.ASFSearchResults, save_dir: Path) -> None:
    """
    Download the .h5 of each product (one polarization per product) in
    save_dir / fileID / fileName. A partial download is removed and downloaded again.
    """
    for result in results:
        props = result.properties
        save_dir_entry = save_dir / props["fileID"]
        save_dir_entry.mkdir(parents=True, exist_ok=True)
        h5_path = save_dir_entry / props["fileName"]
        expected_size = props["bytes"][props["fileName"]]["bytes"]

        # a file with the wrong size is a partial download: remove it to download it again
        if h5_path.exists() and h5_path.stat().st_size != expected_size:
            h5_path.unlink()

        if not h5_path.exists():
            asf_search.download_urls([props["url"]], path=save_dir_entry, processes=1)
        assert h5_path.stat().st_size == expected_size, h5_path


def get_gslc_product_path(
    input_data_path: Path,
    product_id: str,
    polarizations: list[str],
    use_phase_layers: bool = True,
) -> GSLCProductInputPath:
    """
    OPERA CSLC products contain a single polarization, given by the asf_search
    `polarization` property. It must be consistent with the product id (..._S1B_VV_v1.1).
    use_phase_layers=False disables the zoom, filter and decimation (see
    opera_cslc_product_path).
    """
    assert len(polarizations) == 1, polarizations
    pol = polarizations[0]
    assert product_id.split("_")[-2] == pol, (product_id, pol)

    h5_path = input_data_path / product_id / f"{product_id}.h5"
    assert h5_path.exists()

    return opera_cslc_product_path(product_id, h5_path, pol, use_phase_layers)


def build_nodes(
    results: asf_search.ASFSearchResults,
    input_data_path: Path,
    use_phase_layers: bool = True,
) -> list[Node]:
    """
    One node per product, sorted by date. The products must be downloaded in
    input_data_path. use_phase_layers=False disables the zoom, filter and decimation of
    the preprocessing (see opera_cslc_product_path).
    """
    nodes = [
        Node(
            r.properties["fileID"],
            datetime.fromisoformat(r.properties["startTime"]),
            r.properties["pathNumber"],
            get_gslc_product_path(
                input_data_path,
                r.properties["fileID"],
                r.properties["polarization"],
                use_phase_layers,
            ),
            product_burst_id(r.properties["fileID"]),
        )
        for r in results
    ]
    return sorted(nodes, key=lambda x: x.start_time)
