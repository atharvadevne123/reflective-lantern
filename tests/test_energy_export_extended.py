"""Extended tests for app.energy_export – CSV/JSON export and helpers."""

from __future__ import annotations

import pytest

from app.energy_export import (
    aggregate_by_hour,
    count_records_by_field,
    deduplicate_records,
    filter_records,
    partition_records,
    records_to_csv,
    records_to_json,
    sample_records,
    sort_records,
    summarize_export,
    top_buildings_by_kwh,
)

SAMPLE = [
    {"building_id": "B1", "hour": 0, "kwh": 10.0, "ts": 1000},
    {"building_id": "B1", "hour": 1, "kwh": 15.0, "ts": 1001},
    {"building_id": "B2", "hour": 0, "kwh": 5.0, "ts": 1002},
]


class TestRecordsToCsv:
    def test_csv_has_header(self) -> None:
        csv = records_to_csv(SAMPLE)
        lines = csv.strip().splitlines()
        assert len(lines) == len(SAMPLE) + 1

    def test_empty_returns_empty_string(self) -> None:
        assert records_to_csv([]) == ""

    def test_custom_columns_in_header(self) -> None:
        csv = records_to_csv(SAMPLE, columns=["building_id", "kwh"])
        header = csv.splitlines()[0]
        assert "building_id" in header
        assert "kwh" in header


class TestRecordsToJson:
    def test_valid_json(self) -> None:
        import json

        result = records_to_json(SAMPLE)
        parsed = json.loads(result)
        assert len(parsed) == len(SAMPLE)

    def test_empty_returns_array(self) -> None:
        import json

        result = records_to_json([])
        assert json.loads(result) == []


class TestFilterRecords:
    def test_filter_by_field_value(self) -> None:
        result = filter_records(SAMPLE, "building_id", "B1")
        assert all(r["building_id"] == "B1" for r in result)
        assert len(result) == 2

    def test_filter_no_match_returns_empty(self) -> None:
        result = filter_records(SAMPLE, "building_id", "B99")
        assert result == []


class TestAggregateAndSummarize:
    def test_aggregate_by_hour_sums_kwh(self) -> None:
        records = [{"hour": 0, "kwh": 5.0}, {"hour": 0, "kwh": 3.0}, {"hour": 1, "kwh": 2.0}]
        result = aggregate_by_hour(records)
        hour0 = next(r for r in result if r["hour"] == 0)
        assert hour0["kwh"] == pytest.approx(8.0)

    def test_summarize_export_keys(self) -> None:
        summary = summarize_export(SAMPLE)
        assert "total_records" in summary
        assert summary["total_records"] == len(SAMPLE)


class TestHelpers:
    def test_deduplicate_removes_dupes(self) -> None:
        records = [{"id": 1, "v": "a"}, {"id": 1, "v": "a"}, {"id": 2, "v": "b"}]
        result = deduplicate_records(records, key="id")
        assert len(result) == 2

    def test_sort_records_ascending(self) -> None:
        result = sort_records(SAMPLE, field="kwh", reverse=False)
        values = [r["kwh"] for r in result]
        assert values == sorted(values)

    def test_sort_records_descending(self) -> None:
        result = sort_records(SAMPLE, field="kwh", reverse=True)
        values = [r["kwh"] for r in result]
        assert values == sorted(values, reverse=True)

    def test_count_records_by_field(self) -> None:
        counts = count_records_by_field(SAMPLE, "building_id")
        assert counts["B1"] == 2
        assert counts["B2"] == 1

    def test_sample_records_respects_n(self) -> None:
        big = [{"i": i} for i in range(50)]
        sampled = sample_records(big, n=10)
        assert len(sampled) == 10

    def test_top_buildings_by_kwh(self) -> None:
        result = top_buildings_by_kwh(SAMPLE, n=1)
        assert len(result) >= 1

    def test_partition_records_splits_by_value(self) -> None:
        records = [{"group": "A", "v": i} for i in range(5)] + [{"group": "B", "v": i} for i in range(3)]
        matched, rest = partition_records(records, field="group", value="A")
        assert len(matched) == 5
        assert len(rest) == 3
