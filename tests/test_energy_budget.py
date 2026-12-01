"""Tests for the energy_budget module."""

from __future__ import annotations

import pytest

from app.energy_budget import (
    BudgetPeriod,
    BudgetTracker,
    compute_budget_variance,
)

# ---------------------------------------------------------------------------
# BudgetPeriod
# ---------------------------------------------------------------------------


def test_budget_period_no_overspend() -> None:
    bp = BudgetPeriod(label="Q1", budget_kwh=1000.0, actual_kwh=800.0)
    assert bp.is_overspend is False


def test_budget_period_overspend() -> None:
    bp = BudgetPeriod(label="Q1", budget_kwh=1000.0, actual_kwh=1200.0)
    assert bp.is_overspend is True


def test_budget_period_variance_kwh_positive_on_overspend() -> None:
    bp = BudgetPeriod(label="Q1", budget_kwh=1000.0, actual_kwh=1100.0)
    assert bp.variance_kwh == pytest.approx(100.0, abs=1e-4)


def test_budget_period_variance_kwh_negative_on_underspend() -> None:
    bp = BudgetPeriod(label="Q1", budget_kwh=1000.0, actual_kwh=900.0)
    assert bp.variance_kwh == pytest.approx(-100.0, abs=1e-4)


def test_budget_period_variance_pct_exact() -> None:
    bp = BudgetPeriod(label="Q1", budget_kwh=200.0, actual_kwh=250.0)
    assert bp.variance_pct == pytest.approx(25.0, abs=1e-3)


def test_budget_period_variance_pct_zero_budget() -> None:
    bp = BudgetPeriod(label="Q1", budget_kwh=0.0, actual_kwh=0.0)
    assert bp.variance_pct == 0.0


def test_budget_period_to_dict_keys() -> None:
    bp = BudgetPeriod(label="Q1", budget_kwh=500.0, actual_kwh=450.0)
    d = bp.to_dict()
    assert set(d.keys()) == {
        "label",
        "budget_kwh",
        "actual_kwh",
        "variance_kwh",
        "variance_pct",
        "is_overspend",
    }


def test_budget_period_negative_budget_raises() -> None:
    with pytest.raises(ValueError):
        BudgetPeriod(label="X", budget_kwh=-100.0)


def test_budget_period_negative_actual_raises() -> None:
    with pytest.raises(ValueError):
        BudgetPeriod(label="X", budget_kwh=100.0, actual_kwh=-50.0)


def test_budget_period_zero_variance_on_equal() -> None:
    bp = BudgetPeriod(label="X", budget_kwh=100.0, actual_kwh=100.0)
    assert bp.variance_kwh == 0.0
    assert bp.variance_pct == 0.0
    assert bp.is_overspend is False


# ---------------------------------------------------------------------------
# BudgetTracker
# ---------------------------------------------------------------------------


@pytest.fixture()
def tracker() -> BudgetTracker:
    return BudgetTracker(tariff_rate=0.15)


def test_tracker_starts_empty(tracker) -> None:
    assert tracker.period_count == 0


def test_tracker_add_period(tracker) -> None:
    tracker.add_period("2024-Q1", 1000.0)
    assert tracker.period_count == 1


def test_tracker_add_duplicate_raises(tracker) -> None:
    tracker.add_period("2024-Q1", 1000.0)
    with pytest.raises(ValueError, match="already exists"):
        tracker.add_period("2024-Q1", 500.0)


def test_tracker_record_actual_updates_period(tracker) -> None:
    tracker.add_period("2024-Q1", 1000.0)
    period = tracker.record_actual("2024-Q1", 850.0)
    assert period.actual_kwh == 850.0


def test_tracker_record_actual_unknown_period_raises(tracker) -> None:
    with pytest.raises(KeyError, match="not found"):
        tracker.record_actual("nonexistent", 100.0)


def test_tracker_record_negative_actual_raises(tracker) -> None:
    tracker.add_period("Q1", 100.0)
    with pytest.raises(ValueError):
        tracker.record_actual("Q1", -10.0)


def test_tracker_report_total_budget(tracker) -> None:
    tracker.add_period("Q1", 1000.0)
    tracker.add_period("Q2", 2000.0)
    tracker.record_actual("Q1", 900.0)
    tracker.record_actual("Q2", 2100.0)
    report = tracker.report()
    assert report.total_budget_kwh == pytest.approx(3000.0)


def test_tracker_report_total_actual(tracker) -> None:
    tracker.add_period("Q1", 1000.0)
    tracker.record_actual("Q1", 950.0)
    report = tracker.report()
    assert report.total_actual_kwh == pytest.approx(950.0)


def test_tracker_report_overspend_count(tracker) -> None:
    tracker.add_period("Q1", 1000.0)
    tracker.add_period("Q2", 500.0)
    tracker.record_actual("Q1", 1200.0)
    tracker.record_actual("Q2", 400.0)
    report = tracker.report()
    assert report.overspend_periods == 1


def test_tracker_report_overall_variance_pct(tracker) -> None:
    tracker.add_period("Q1", 100.0)
    tracker.record_actual("Q1", 110.0)
    report = tracker.report()
    assert report.overall_variance_pct == pytest.approx(10.0, abs=1e-3)


def test_tracker_report_empty(tracker) -> None:
    report = tracker.report()
    assert report.total_budget_kwh == 0.0
    assert report.total_actual_kwh == 0.0
    assert report.period_count == 0


# ---------------------------------------------------------------------------
# BudgetVarianceReport.to_dict
# ---------------------------------------------------------------------------


def test_report_to_dict_has_expected_keys(tracker) -> None:
    tracker.add_period("Q1", 100.0)
    tracker.record_actual("Q1", 90.0)
    d = tracker.report().to_dict()
    expected = {
        "total_budget_kwh",
        "total_actual_kwh",
        "total_variance_kwh",
        "overall_variance_pct",
        "overspend_periods",
        "period_count",
        "periods",
    }
    assert set(d.keys()) == expected


# ---------------------------------------------------------------------------
# compute_budget_variance convenience wrapper
# ---------------------------------------------------------------------------


def test_compute_budget_variance_basic() -> None:
    result = compute_budget_variance([100.0, 200.0], [110.0, 180.0])
    assert result["period_count"] == 2
    assert result["overspend_periods"] == 1


def test_compute_budget_variance_with_labels() -> None:
    result = compute_budget_variance([500.0, 600.0], [480.0, 650.0], labels=["Jan", "Feb"])
    labels = [p["label"] for p in result["periods"]]
    assert "Jan" in labels
    assert "Feb" in labels


def test_compute_budget_variance_mismatched_raises() -> None:
    with pytest.raises(ValueError, match="equal length"):
        compute_budget_variance([100.0], [110.0, 90.0])


@pytest.mark.parametrize(
    "planned,actual,expected_overspend",
    [
        ([100.0, 100.0, 100.0], [90.0, 90.0, 90.0], 0),
        ([100.0, 100.0, 100.0], [110.0, 110.0, 110.0], 3),
        ([100.0, 100.0, 100.0], [100.0, 110.0, 90.0], 1),
    ],
)
def test_compute_budget_variance_overspend_count(
    planned: list, actual: list, expected_overspend: int
) -> None:
    result = compute_budget_variance(planned, actual)
    assert result["overspend_periods"] == expected_overspend
