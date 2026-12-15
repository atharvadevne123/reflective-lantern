"""Extended tests for app/data_quality.py – completeness_score, null_rate, duplicate_rate."""

from __future__ import annotations

import pytest

from app.data_quality import completeness_score, duplicate_rate, null_rate


class TestCompletenessScore:
    def test_all_fields_present(self) -> None:
        records = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
        assert completeness_score(records, ["a", "b"]) == pytest.approx(1.0)

    def test_all_fields_missing(self) -> None:
        records = [{}, {}]
        assert completeness_score(records, ["a", "b"]) == pytest.approx(0.0)

    def test_half_complete(self) -> None:
        records = [{"a": 1, "b": None}, {"a": None, "b": 2}]
        result = completeness_score(records, ["a", "b"])
        assert result == pytest.approx(0.5)

    def test_empty_records_returns_zero(self) -> None:
        assert completeness_score([], ["a"]) == pytest.approx(0.0)

    def test_empty_fields_returns_zero(self) -> None:
        assert completeness_score([{"a": 1}], []) == pytest.approx(0.0)

    def test_single_record_full(self) -> None:
        assert completeness_score([{"x": 42}], ["x"]) == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "records,fields,expected",
        [
            ([{"a": 1}, {"a": None}], ["a"], 0.5),
            ([{"a": 1, "b": 1}], ["a", "b"], 1.0),
        ],
    )
    def test_parametrized(self, records, fields, expected) -> None:
        assert completeness_score(records, fields) == pytest.approx(expected)


class TestNullRate:
    def test_no_nulls(self) -> None:
        records = [{"x": 1}, {"x": 2}]
        assert null_rate(records, "x") == pytest.approx(0.0)

    def test_all_nulls(self) -> None:
        records = [{"x": None}, {"x": None}]
        assert null_rate(records, "x") == pytest.approx(1.0)

    def test_half_nulls(self) -> None:
        records = [{"x": 1}, {"x": None}]
        assert null_rate(records, "x") == pytest.approx(0.5)

    def test_empty_list_returns_zero(self) -> None:
        assert null_rate([], "x") == pytest.approx(0.0)

    def test_missing_field_treated_as_null(self) -> None:
        records = [{"y": 1}, {"y": 2}]
        assert null_rate(records, "x") == pytest.approx(1.0)


class TestDuplicateRate:
    def test_no_duplicates(self) -> None:
        records = [{"id": 1}, {"id": 2}, {"id": 3}]
        assert duplicate_rate(records, ["id"]) == pytest.approx(0.0)

    def test_all_duplicates(self) -> None:
        records = [{"id": 1}, {"id": 1}, {"id": 1}]
        result = duplicate_rate(records, ["id"])
        # 2 of 3 are duplicates → 2/3
        assert result == pytest.approx(2 / 3, rel=1e-4)

    def test_half_duplicates(self) -> None:
        records = [{"id": 1}, {"id": 2}, {"id": 1}]
        result = duplicate_rate(records, ["id"])
        # 1 of 3 is a duplicate → 1/3
        assert result == pytest.approx(1 / 3, rel=1e-4)

    def test_empty_list_returns_zero(self) -> None:
        assert duplicate_rate([], ["id"]) == pytest.approx(0.0)

    def test_composite_key(self) -> None:
        records = [
            {"a": 1, "b": 1},
            {"a": 1, "b": 2},
            {"a": 1, "b": 1},  # duplicate
        ]
        result = duplicate_rate(records, ["a", "b"])
        assert result == pytest.approx(1 / 3, rel=1e-4)
