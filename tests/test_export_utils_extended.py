"""Extended tests for app.export_utils – chunking, flattening, and export helpers."""

from __future__ import annotations

import json

import pytest

from app.export_utils import (
    chunk_iterable,
    export_records,
    flatten_record,
    records_to_csv,
    records_to_jsonl,
)

SAMPLE = [
    {"id": 1, "kwh": 10.0, "meta": {"tag": "A"}},
    {"id": 2, "kwh": 20.0, "meta": {"tag": "B"}},
    {"id": 3, "kwh": 30.0, "meta": {"tag": "C"}},
]


class TestFlattenRecord:
    def test_flat_record_unchanged(self) -> None:
        rec = {"a": 1, "b": "x"}
        result = flatten_record(rec)
        assert result["a"] == 1

    def test_nested_dict_flattened(self) -> None:
        rec = {"outer": {"inner": 42}}
        result = flatten_record(rec)
        assert any("inner" in k for k in result)

    def test_empty_record_returns_empty(self) -> None:
        assert flatten_record({}) == {}


class TestChunkIterable:
    @pytest.mark.parametrize(
        "total,size,expected_chunks",
        [(9, 3, 3), (10, 3, 4), (5, 10, 1), (0, 5, 0)],
    )
    def test_chunk_count(self, total: int, size: int, expected_chunks: int) -> None:
        items = list(range(total))
        chunks = list(chunk_iterable(items, size))
        assert len(chunks) == expected_chunks

    def test_all_items_preserved(self) -> None:
        items = list(range(15))
        chunks = list(chunk_iterable(items, 4))
        flat = [item for chunk in chunks for item in chunk]
        assert flat == items

    def test_last_chunk_may_be_smaller(self) -> None:
        chunks = list(chunk_iterable(range(7), 3))
        assert len(chunks[-1]) == 1


class TestRecordsToCsv:
    def test_header_matches_columns(self) -> None:
        simple = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
        csv = records_to_csv(simple)
        lines = csv.strip().splitlines()
        assert lines[0].startswith("a") or lines[0].startswith("b")

    def test_empty_returns_empty_string(self) -> None:
        assert records_to_csv([]) == ""

    def test_row_count_matches(self) -> None:
        simple = [{"x": i} for i in range(5)]
        lines = records_to_csv(simple).strip().splitlines()
        assert len(lines) == 6  # header + 5 data


class TestRecordsToJsonl:
    def test_one_line_per_record(self) -> None:
        simple = [{"k": i} for i in range(4)]
        lines = records_to_jsonl(simple).strip().splitlines()
        assert len(lines) == 4

    def test_each_line_valid_json(self) -> None:
        lines = records_to_jsonl(SAMPLE).strip().splitlines()
        for line in lines:
            parsed = json.loads(line)
            assert "id" in parsed

    def test_empty_returns_empty_or_newline(self) -> None:
        result = records_to_jsonl([])
        assert result.strip() == ""


class TestExportRecords:
    def test_export_csv_format(self) -> None:
        simple = [{"a": 1}, {"a": 2}]
        result = export_records(simple, format="csv")
        assert isinstance(result, (str, bytes))

    def test_export_jsonl_format(self) -> None:
        simple = [{"a": 1}, {"a": 2}]
        result = export_records(simple, format="jsonl")
        assert isinstance(result, (str, bytes))
