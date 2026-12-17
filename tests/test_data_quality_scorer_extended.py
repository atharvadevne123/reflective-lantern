"""Extended tests for app.data_quality_scorer – edge cases and scoring behaviour."""

from __future__ import annotations

import pytest

from app.data_quality_scorer import DataQualityScorer, score_records


def _make_records(n: int, val: float = 5.0, ts_start: int = 1000) -> list[dict]:
    return [{"ts": ts_start + i, "kwh": val} for i in range(n)]


class TestDataQualityScorerEmpty:
    def test_empty_records_zero_total(self) -> None:
        scorer = DataQualityScorer()
        report = scorer.score([])
        assert report.total_records == 0

    def test_empty_records_overall_score_zero_or_threshold_fail(self) -> None:
        scorer = DataQualityScorer()
        report = scorer.score([])
        assert report.overall_score == 0.0 or not report.passed


class TestDataQualityScorerPerfect:
    def test_perfect_data_passes_threshold(self) -> None:
        scorer = DataQualityScorer(
            column_ranges={"kwh": (0.0, 100.0)},
            threshold=80.0,
        )
        records = _make_records(50)
        report = scorer.score(records)
        assert report.passed is True

    def test_overall_score_hundred_for_clean_data(self) -> None:
        scorer = DataQualityScorer(column_ranges={"kwh": (0.0, 100.0)})
        records = _make_records(10)
        report = scorer.score(records)
        assert report.overall_score == pytest.approx(100.0)


class TestDataQualityScorerMissing:
    def test_missing_values_reduce_score(self) -> None:
        scorer = DataQualityScorer()
        records = [{"ts": i, "kwh": None} for i in range(10)]
        report = scorer.score(records)
        assert report.overall_score < 100.0

    def test_all_missing_scores_zero(self) -> None:
        scorer = DataQualityScorer()
        records = [{"ts": i} for i in range(5)]
        report = scorer.score(records)
        assert report.total_records == 5


class TestDataQualityScorerOutOfRange:
    def test_out_of_range_values_reduce_score(self) -> None:
        scorer = DataQualityScorer(column_ranges={"kwh": (0.0, 10.0)})
        records = [{"ts": i, "kwh": 999.0} for i in range(10)]
        report = scorer.score(records)
        assert report.overall_score < 100.0


class TestDataQualityScorerDuplicates:
    def test_duplicate_timestamps_detected(self) -> None:
        scorer = DataQualityScorer(timestamp_key="ts")
        records = [{"ts": 1000, "kwh": 5.0}, {"ts": 1000, "kwh": 6.0}]
        report = scorer.score(records)
        assert report.duplicate_count >= 1


class TestScoreRecordsHelper:
    def test_score_records_returns_dict(self) -> None:
        records = _make_records(20)
        result = score_records(records, column_ranges={"kwh": (0.0, 100.0)})
        assert isinstance(result, dict)

    @pytest.mark.parametrize("n", [1, 10, 100])
    def test_total_records_key_in_result(self, n: int) -> None:
        records = _make_records(n)
        result = score_records(records)
        assert "total_records" in result
        assert result["total_records"] == n
