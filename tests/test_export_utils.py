"""Tests for data export utility functions."""

from __future__ import annotations

import csv
import io
import json

import pytest

from app.export_utils import (
    ExportFormat,
    chunk_iterable,
    export_records,
    flatten_record,
    records_to_csv,
    records_to_jsonl,
)


# ---------------------------------------------------------------------------
# flatten_record
# ---------------------------------------------------------------------------


def test_flatten_flat_dict() -> None:
    assert flatten_record({"a": 1, "b": 2}) == {"a": 1, "b": 2}


def test_flatten_nested_dict() -> None:
    result = flatten_record({"a": {"b": 1, "c": 2}, "d": 3})
    assert result == {"a.b": 1, "a.c": 2, "d": 3}


def test_flatten_deeply_nested() -> None:
    result = flatten_record({"x": {"y": {"z": 42}}})
    assert result == {"x.y.z": 42}


def test_flatten_custom_separator() -> None:
    result = flatten_record({"a": {"b": 1}}, sep="_")
    assert result == {"a_b": 1}


def test_flatten_empty_dict() -> None:
    assert flatten_record({}) == {}


def test_flatten_non_dict_values_preserved() -> None:
    result = flatten_record({"a": [1, 2, 3], "b": None})
    assert result == {"a": [1, 2, 3], "b": None}


# ---------------------------------------------------------------------------
# chunk_iterable
# ---------------------------------------------------------------------------


def test_chunk_even_split() -> None:
    chunks = list(chunk_iterable(range(6), 2))
    assert chunks == [[0, 1], [2, 3], [4, 5]]


def test_chunk_uneven_last_chunk() -> None:
    chunks = list(chunk_iterable(range(5), 2))
    assert chunks == [[0, 1], [2, 3], [4]]


def test_chunk_single_element() -> None:
    chunks = list(chunk_iterable([42], 10))
    assert chunks == [[42]]


def test_chunk_empty_iterable() -> None:
    assert list(chunk_iterable([], 5)) == []


def test_chunk_size_zero_raises() -> None:
    with pytest.raises(ValueError, match="chunk size must be >= 1"):
        list(chunk_iterable([1, 2, 3], 0))


def test_chunk_size_larger_than_iterable() -> None:
    chunks = list(chunk_iterable([1, 2], 100))
    assert chunks == [[1, 2]]


# ---------------------------------------------------------------------------
# records_to_csv
# ---------------------------------------------------------------------------

SAMPLE_RECORDS = [
    {"ts": "2024-01-01", "kwh": 1.5, "cost": 0.23},
    {"ts": "2024-01-02", "kwh": 2.0, "cost": 0.30},
]


def test_csv_header_row() -> None:
    result = records_to_csv(SAMPLE_RECORDS)
    reader = csv.DictReader(io.StringIO(result))
    rows = list(reader)
    assert len(rows) == 2
    assert set(reader.fieldnames or []) == {"ts", "kwh", "cost"}


def test_csv_values_match_records() -> None:
    result = records_to_csv(SAMPLE_RECORDS)
    reader = csv.DictReader(io.StringIO(result))
    rows = list(reader)
    assert rows[0]["kwh"] == "1.5"
    assert rows[1]["ts"] == "2024-01-02"


def test_csv_explicit_fieldnames_order() -> None:
    result = records_to_csv(SAMPLE_RECORDS, fieldnames=["cost", "ts", "kwh"])
    first_line = result.splitlines()[0]
    assert first_line == "cost,ts,kwh"


def test_csv_empty_records_with_fieldnames() -> None:
    result = records_to_csv([], fieldnames=["a", "b"])
    assert "a,b" in result


def test_csv_empty_records_no_fieldnames_raises() -> None:
    with pytest.raises(ValueError):
        records_to_csv([])


def test_csv_nested_flattened_by_default() -> None:
    records = [{"meta": {"ts": "2024-01-01"}, "kwh": 1.5}]
    result = records_to_csv(records)
    assert "meta.ts" in result


def test_csv_flatten_false_keeps_nested() -> None:
    records = [{"meta": {"ts": "2024-01-01"}, "kwh": 1.5}]
    result = records_to_csv(records, flatten=False)
    assert "meta.ts" not in result


# ---------------------------------------------------------------------------
# records_to_jsonl
# ---------------------------------------------------------------------------


def test_jsonl_one_line_per_record() -> None:
    result = records_to_jsonl(SAMPLE_RECORDS)
    lines = [l for l in result.splitlines() if l.strip()]
    assert len(lines) == 2


def test_jsonl_valid_json_per_line() -> None:
    result = records_to_jsonl(SAMPLE_RECORDS)
    for line in result.splitlines():
        obj = json.loads(line)
        assert isinstance(obj, dict)


def test_jsonl_values_preserved() -> None:
    result = records_to_jsonl(SAMPLE_RECORDS)
    first = json.loads(result.splitlines()[0])
    assert first["kwh"] == 1.5


def test_jsonl_empty_records() -> None:
    assert records_to_jsonl([]) == ""


def test_jsonl_flatten_option() -> None:
    records = [{"meta": {"ts": "2024-01-01"}, "kwh": 1.0}]
    result = records_to_jsonl(records, flatten=True)
    obj = json.loads(result.strip())
    assert "meta.ts" in obj


# ---------------------------------------------------------------------------
# export_records dispatcher
# ---------------------------------------------------------------------------


def test_export_csv_format() -> None:
    result = export_records(SAMPLE_RECORDS, fmt="csv")
    assert "kwh" in result.splitlines()[0]


def test_export_jsonl_format() -> None:
    result = export_records(SAMPLE_RECORDS, fmt="jsonl")
    lines = result.strip().splitlines()
    assert len(lines) == 2
    json.loads(lines[0])


def test_export_json_format() -> None:
    result = export_records(SAMPLE_RECORDS, fmt="json")
    data = json.loads(result)
    assert isinstance(data, list)
    assert len(data) == 2


def test_export_invalid_format_raises() -> None:
    with pytest.raises(ValueError, match="unsupported export format"):
        export_records(SAMPLE_RECORDS, fmt="parquet")


@pytest.mark.parametrize("fmt", ["csv", "jsonl", "json"])
def test_export_all_formats_non_empty(fmt) -> None:
    result = export_records(SAMPLE_RECORDS, fmt=fmt)
    assert len(result) > 0
