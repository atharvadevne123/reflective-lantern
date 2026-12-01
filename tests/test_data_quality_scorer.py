"""Tests for the data quality scorer module."""

from __future__ import annotations

import pytest

from app.data_quality_scorer import (
    ColumnQuality,
    DataQualityReport,
    DataQualityScorer,
    score_records,
)

CLEAN_RECORDS = [
    {"ts": "2024-01-01T00:00", "kwh": 1.0, "voltage": 230.0},
    {"ts": "2024-01-01T01:00", "kwh": 1.5, "voltage": 231.0},
    {"ts": "2024-01-01T02:00", "kwh": 0.8, "voltage": 229.5},
]


# ---------------------------------------------------------------------------
# ColumnQuality
# ---------------------------------------------------------------------------


def test_column_quality_to_dict_keys() -> None:
    cq = ColumnQuality(name="kwh", total=10, missing_count=1, out_of_range_count=0)
    d = cq.to_dict()
    assert set(d.keys()) == {
        "name",
        "total",
        "missing_count",
        "out_of_range_count",
        "completeness",
        "validity",
        "score",
    }


def test_column_quality_completeness_default() -> None:
    cq = ColumnQuality(name="kwh", total=10)
    assert cq.completeness == 1.0


# ---------------------------------------------------------------------------
# DataQualityReport
# ---------------------------------------------------------------------------


def test_report_to_dict_has_columns_list() -> None:
    report = DataQualityReport(total_records=5)
    d = report.to_dict()
    assert "columns" in d
    assert isinstance(d["columns"], list)


def test_report_passed_default_true() -> None:
    report = DataQualityReport(total_records=5, overall_score=90.0)
    report.passed = report.overall_score >= report.threshold
    assert report.passed is True


# ---------------------------------------------------------------------------
# DataQualityScorer.score
# ---------------------------------------------------------------------------


@pytest.fixture()
def scorer() -> DataQualityScorer:
    return DataQualityScorer(
        column_ranges={"kwh": (0.0, 10.0), "voltage": (200.0, 250.0)},
        timestamp_key="ts",
        threshold=80.0,
    )


def test_score_clean_records_passes(scorer) -> None:
    report = scorer.score(CLEAN_RECORDS)
    assert report.passed is True
    assert report.overall_score > 80.0


def test_score_empty_records(scorer) -> None:
    report = scorer.score([])
    assert report.total_records == 0
    assert report.overall_score == 100.0


def test_score_missing_values_lowers_score(scorer) -> None:
    records = [
        {"ts": "2024-01-01T00:00", "kwh": None, "voltage": 230.0},
        {"ts": "2024-01-01T01:00", "kwh": 1.5, "voltage": None},
        {"ts": "2024-01-01T02:00", "kwh": 0.8, "voltage": 229.5},
    ]
    report = scorer.score(records)
    assert report.overall_score < 100.0


def test_score_out_of_range_lowers_validity(scorer) -> None:
    records = [
        {"ts": "2024-01-01T00:00", "kwh": 999.9, "voltage": 230.0},
        {"ts": "2024-01-01T01:00", "kwh": 1.5, "voltage": 230.0},
    ]
    report = scorer.score(records)
    kwh_col = next(c for c in report.columns if c.name == "kwh")
    assert kwh_col.out_of_range_count == 1
    assert kwh_col.validity < 1.0


def test_score_duplicate_timestamps(scorer) -> None:
    records = [
        {"ts": "2024-01-01T00:00", "kwh": 1.0, "voltage": 230.0},
        {"ts": "2024-01-01T00:00", "kwh": 1.1, "voltage": 231.0},
        {"ts": "2024-01-01T01:00", "kwh": 1.5, "voltage": 229.0},
    ]
    report = scorer.score(records)
    assert report.duplicate_count == 1


def test_score_duplicate_penalty_applied(scorer) -> None:
    records_no_dup = CLEAN_RECORDS
    records_with_dup = [
        {"ts": "2024-01-01T00:00", "kwh": 1.0, "voltage": 230.0},
        {"ts": "2024-01-01T00:00", "kwh": 1.0, "voltage": 230.0},
        {"ts": "2024-01-01T01:00", "kwh": 1.5, "voltage": 230.0},
    ]
    report_clean = scorer.score(records_no_dup)
    report_dup = scorer.score(records_with_dup)
    assert report_dup.overall_score < report_clean.overall_score


def test_score_no_timestamp_key() -> None:
    s = DataQualityScorer(timestamp_key=None)
    records = [{"kwh": 1.0}, {"kwh": 1.0}]
    report = s.score(records)
    assert report.duplicate_count == 0


def test_score_columns_sorted_alphabetically(scorer) -> None:
    report = scorer.score(CLEAN_RECORDS)
    names = [c.name for c in report.columns]
    assert names == sorted(names)


def test_score_all_null_column(scorer) -> None:
    records = [
        {"ts": "2024-01-01T00:00", "kwh": None, "voltage": 230.0},
        {"ts": "2024-01-01T01:00", "kwh": None, "voltage": 231.0},
    ]
    report = scorer.score(records)
    kwh_col = next(c for c in report.columns if c.name == "kwh")
    assert kwh_col.completeness == 0.0
    assert kwh_col.score == 0.0


def test_score_threshold_fail(scorer) -> None:
    records = [{"ts": f"t{i}", "kwh": None, "voltage": None} for i in range(10)]
    report = scorer.score(records)
    assert report.passed is False


def test_score_report_total_records(scorer) -> None:
    report = scorer.score(CLEAN_RECORDS)
    assert report.total_records == 3


# ---------------------------------------------------------------------------
# score_records convenience wrapper
# ---------------------------------------------------------------------------


def test_score_records_returns_dict() -> None:
    result = score_records(CLEAN_RECORDS)
    assert isinstance(result, dict)
    assert "overall_score" in result
    assert "passed" in result
    assert "columns" in result


def test_score_records_with_ranges() -> None:
    result = score_records(
        CLEAN_RECORDS,
        column_ranges={"kwh": (0.0, 5.0), "voltage": (200.0, 250.0)},
        threshold=70.0,
    )
    assert result["passed"] is True


@pytest.mark.parametrize("threshold", [0.0, 50.0, 80.0, 100.0])
def test_score_records_various_thresholds(threshold) -> None:
    result = score_records(CLEAN_RECORDS, threshold=threshold)
    assert result["threshold"] == threshold
    assert isinstance(result["passed"], bool)
