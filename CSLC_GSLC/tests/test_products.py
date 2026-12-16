"""Tests of the selection of the products of several bursts (no network, no data)."""

from datetime import date, datetime
from types import SimpleNamespace

import pytest

from coregistration.graph import Node
from coregistration.products import find_cslc_product, product_burst_id, select_products, static_product_path

B1, B2 = "T071_151216_IW1", "T071_151217_IW1"


def fake_result(burst, acquisition, production, pol="VV"):
    """Result with the properties used by select_products. acquisition: 20260803T135124Z."""
    file_id = (
        f"OPERA_L2_CSLC-S1_{burst.replace('_', '-')}_{acquisition}_{production}_S1D_{pol}_v1.1"
    )
    start = datetime.strptime(acquisition, "%Y%m%dT%H%M%SZ").isoformat() + "Z"
    return SimpleNamespace(
        properties={"fileID": file_id, "startTime": start, "polarization": [pol]}
    )


def ids(results):
    return [r.properties["fileID"] for r in results]


def test_product_burst_id():
    assert product_burst_id(fake_result(B1, "20260803T135124Z", "20261010T180147Z").properties["fileID"]) == B1


def test_keeps_only_the_dates_with_all_the_bursts():
    results = [
        fake_result(B1, "20260803T135124Z", "20261010T180147Z"),
        fake_result(B2, "20260803T135127Z", "20261010T180147Z"),  # seconds apart: same date
        fake_result(B1, "20260809T135112Z", "20260810T093546Z"),  # B2 missing
        fake_result(B2, "20260815T135128Z", "20261010T122441Z"),  # B1 missing
    ]
    selected = select_products(results, [B1, B2])
    assert [product_burst_id(i) for i in ids(selected)] == [B1, B2]
    assert all("20260803" in i for i in ids(selected))


def test_keeps_the_latest_production_of_a_reprocessed_product():
    old = fake_result(B1, "20260815T135125Z", "20261010T122241Z")
    new = fake_result(B1, "20260815T135125Z", "20261010T122441Z")
    other = fake_result(B2, "20260815T135128Z", "20261010T122241Z")
    for order in ([old, new, other], [new, old, other]):
        selected = select_products(order, [B1, B2])
        assert ids(selected) == [new.properties["fileID"], other.properties["fileID"]]


def test_sorted_by_date_then_burst():
    results = [
        fake_result(B2, "20260809T135114Z", "20260810T093546Z"),
        fake_result(B1, "20260809T135112Z", "20260810T093546Z"),
        fake_result(B2, "20260803T135127Z", "20261010T180147Z"),
        fake_result(B1, "20260803T135124Z", "20261010T180147Z"),
    ]
    selected = select_products(results, [B1, B2])
    assert [(r.properties["startTime"][:10], product_burst_id(r.properties["fileID"])) for r in selected] == [
        ("2026-08-03", B1), ("2026-08-03", B2), ("2026-08-09", B1), ("2026-08-09", B2),
    ]


def test_missing_burst_raises():
    with pytest.raises(AssertionError, match="No product found"):
        select_products([fake_result(B1, "20260803T135124Z", "20261010T180147Z")], [B1, B2])


def test_short_id_is_unique_per_burst_and_date():
    day = datetime(2026, 8, 3, 13, 51, 24)
    n1, n2 = (Node("p", day, 71, None, burst) for burst in (B1, B2))
    assert n1.short_id == f"{B1}_20260803"
    assert n1.short_id != n2.short_id
    # without a burst id: track and date
    assert Node("p", day, 71, None).short_id == "T071_20260803"


def fake_static(burst, validity):
    file_id = f"OPERA_L2_CSLC-S1-STATIC_{burst.replace('_', '-')}_{validity}_S1A_v1.0"
    return SimpleNamespace(properties={"fileID": file_id, "fileName": f"{file_id}.h5"})


def test_static_product_path(tmp_path):
    results = [fake_static(B1, "20140403"), fake_static(B2, "20140403")]
    for r in results:
        folder = tmp_path / r.properties["fileID"]
        folder.mkdir()
        (folder / r.properties["fileName"]).touch()
    assert "T071-151216-IW1" in static_product_path(tmp_path, results, B1).name
    assert "T071-151217-IW1" in static_product_path(tmp_path, results, B2).name


def test_static_product_path_errors(tmp_path):
    results = [fake_static(B1, "20140403")]
    with pytest.raises(AssertionError, match="Expected one static product"):
        static_product_path(tmp_path, results, B2)  # other burst
    with pytest.raises(AssertionError, match="Expected one static product"):
        static_product_path(tmp_path, results + [fake_static(B1, "20260101")], B1)  # two versions
    with pytest.raises(AssertionError, match="not downloaded"):
        static_product_path(tmp_path, results, B1)


def test_find_cslc_product(tmp_path):
    def make(burst, acquisition, production):
        file_id = f"OPERA_L2_CSLC-S1_{burst.replace('_', '-')}_{acquisition}_{production}_S1D_VV_v1.1"
        (tmp_path / file_id).mkdir()
        (tmp_path / file_id / f"{file_id}.h5").touch()
        return tmp_path / file_id / f"{file_id}.h5"

    p1 = make(B1, "20260803T135124Z", "20261010T180147Z")
    p2 = make(B2, "20260803T135127Z", "20261010T180147Z")
    make(B1, "20260809T135112Z", "20260810T093546Z")
    assert find_cslc_product(tmp_path, B1, date(2026, 8, 3)) == p1
    assert find_cslc_product(tmp_path, B2, date(2026, 8, 3)) == p2
    with pytest.raises(AssertionError, match="Expected one CSLC product"):
        find_cslc_product(tmp_path, B2, date(2026, 8, 9))  # not downloaded
    make(B1, "20260803T135124Z", "20270101T000000Z")  # a second version of the same product
    with pytest.raises(AssertionError, match="Expected one CSLC product"):
        find_cslc_product(tmp_path, B1, date(2026, 8, 3))
