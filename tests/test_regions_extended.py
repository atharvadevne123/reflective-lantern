"""Extended tests for regions module."""

from __future__ import annotations

from app.regions import (
    KNOWN_REGIONS,
    compare_peak_loads,
    get_all_region_ids,
    get_peak_load,
    get_region,
    get_region_name,
    get_region_timezone,
    get_regions_by_timezone,
    highest_peak_region,
    list_regions,
    lowest_peak_region,
    region_count,
)


def test_known_regions_non_empty() -> None:
    assert len(KNOWN_REGIONS) > 0


def test_get_region_known() -> None:
    result = get_region("northeast")
    assert result is not None
    assert result["name"] == "Northeast Grid"


def test_get_region_unknown() -> None:
    assert get_region("unknown_xyz") is None


def test_get_region_case_insensitive() -> None:
    result = get_region("MIDWEST")
    assert result is not None


def test_list_regions_includes_id() -> None:
    regions = list_regions()
    assert all("id" in r for r in regions)
    assert len(regions) == len(KNOWN_REGIONS)


def test_get_region_name_known() -> None:
    name = get_region_name("south")
    assert isinstance(name, str)
    assert len(name) > 0


def test_get_region_name_unknown() -> None:
    result = get_region_name("xyz_does_not_exist")
    assert result is None or isinstance(result, str)


def test_get_region_timezone_known() -> None:
    tz = get_region_timezone("northeast")
    assert tz == "America/New_York"


def test_get_peak_load_known() -> None:
    load = get_peak_load("south")
    assert load == 14000


def test_get_all_region_ids() -> None:
    ids = get_all_region_ids()
    assert "northeast" in ids
    assert "west" in ids


def test_region_count() -> None:
    assert region_count() == len(KNOWN_REGIONS)


def test_get_regions_by_timezone() -> None:
    regions = get_regions_by_timezone("America/New_York")
    assert len(regions) >= 1
    assert all(r.get("timezone") == "America/New_York" for r in regions)


def test_highest_peak_region() -> None:
    result = highest_peak_region()
    assert result is not None
    peak = result.get("peak_load_mw", 0)
    assert peak > 0


def test_lowest_peak_region() -> None:
    result = lowest_peak_region()
    assert result is not None


def test_compare_peak_loads() -> None:
    result = compare_peak_loads("northeast", "west")
    assert isinstance(result, dict)
    assert "diff_mw" in result or len(result) > 0
