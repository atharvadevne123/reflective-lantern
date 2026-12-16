"""Extended tests for data_quality module."""
import pytest

from app.data_quality import (
    completeness_score,
    duplicate_rate,
    field_completeness,
    null_rate,
    outlier_count_iqr,
)


class TestCompletenessScore:
    def test_all_complete(self):
        recs = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
        assert completeness_score(recs, ["a", "b"]) == pytest.approx(1.0)

    def test_half_complete(self):
        recs = [{"a": 1, "b": 2}, {"a": None, "b": 3}, {"a": 3, "b": None}]
        result = completeness_score(recs, ["a", "b"])
        assert 0.0 < result < 1.0

    def test_no_records(self):
        result = completeness_score([], ["a", "b"])
        assert result == pytest.approx(0.0)


class TestNullRate:
    def test_no_nulls(self):
        recs = [{"a": 1}, {"a": 2}, {"a": 3}]
        assert null_rate(recs, "a") == pytest.approx(0.0)

    def test_all_null(self):
        recs = [{"a": None}, {"a": None}]
        assert null_rate(recs, "a") == pytest.approx(1.0)

    def test_one_third_null(self):
        recs = [{"a": 1}, {"a": None}, {"a": 3}]
        assert null_rate(recs, "a") == pytest.approx(1 / 3, rel=1e-3)


class TestDuplicateRate:
    def test_no_duplicates(self):
        recs = [{"id": 1}, {"id": 2}, {"id": 3}]
        assert duplicate_rate(recs, ["id"]) == pytest.approx(0.0)

    def test_one_third_duplicate(self):
        recs = [{"id": 1}, {"id": 1}, {"id": 2}]
        result = duplicate_rate(recs, ["id"])
        assert result == pytest.approx(1 / 3, rel=1e-3)

    def test_all_duplicate(self):
        recs = [{"id": 1}, {"id": 1}, {"id": 1}]
        result = duplicate_rate(recs, ["id"])
        assert result > 0.0


class TestOutlierCountIqr:
    def test_no_outliers(self):
        recs = [{"v": float(i)} for i in range(10)]
        assert outlier_count_iqr(recs, "v") == 0

    def test_one_outlier(self):
        recs = [{"v": float(i)} for i in range(10)] + [{"v": 1000.0}]
        assert outlier_count_iqr(recs, "v") == 1

    def test_stricter_multiplier_finds_more(self):
        recs = [{"v": float(i)} for i in range(20)] + [{"v": 100.0}]
        lenient = outlier_count_iqr(recs, "v", multiplier=5.0)
        strict = outlier_count_iqr(recs, "v", multiplier=0.5)
        assert strict >= lenient


class TestFieldCompleteness:
    def test_all_present(self):
        recs = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
        result = field_completeness(recs, ["a", "b"])
        assert result["a"] == pytest.approx(1.0)
        assert result["b"] == pytest.approx(1.0)

    def test_half_missing(self):
        recs = [{"a": 1, "b": None}, {"a": None, "b": 2}]
        result = field_completeness(recs, ["a", "b"])
        assert result["a"] == pytest.approx(0.5)
        assert result["b"] == pytest.approx(0.5)
