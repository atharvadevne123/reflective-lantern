"""Tests for the rate_calculator module."""

from __future__ import annotations

import pytest

from app.rate_calculator import (
    RateSchedule,
    TierRate,
    TouRate,
    compute_demand_charge,
    compute_tiered_cost,
    compute_tou_cost,
)

# ---------------------------------------------------------------------------
# TouRate
# ---------------------------------------------------------------------------


def test_tou_rate_on_peak_hour() -> None:
    tou = TouRate(on_peak_rate=0.20, off_peak_rate=0.08, peak_start_hour=9, peak_end_hour=21)
    assert tou.rate_for_hour(12) == pytest.approx(0.20)


def test_tou_rate_off_peak_before_start() -> None:
    tou = TouRate(on_peak_rate=0.20, off_peak_rate=0.08, peak_start_hour=9, peak_end_hour=21)
    assert tou.rate_for_hour(7) == pytest.approx(0.08)


def test_tou_rate_off_peak_after_end() -> None:
    tou = TouRate(on_peak_rate=0.20, off_peak_rate=0.08, peak_start_hour=9, peak_end_hour=21)
    assert tou.rate_for_hour(21) == pytest.approx(0.08)


def test_tou_rate_boundary_start() -> None:
    tou = TouRate(on_peak_rate=0.20, off_peak_rate=0.08, peak_start_hour=9, peak_end_hour=21)
    assert tou.rate_for_hour(9) == pytest.approx(0.20)


@pytest.mark.parametrize(
    "hour,expected_rate",
    [
        (0, 0.08),
        (8, 0.08),
        (9, 0.20),
        (15, 0.20),
        (20, 0.20),
        (21, 0.08),
        (23, 0.08),
    ],
)
def test_tou_rate_all_hours(hour: int, expected_rate: float) -> None:
    tou = TouRate(on_peak_rate=0.20, off_peak_rate=0.08, peak_start_hour=9, peak_end_hour=21)
    assert tou.rate_for_hour(hour) == pytest.approx(expected_rate)


# ---------------------------------------------------------------------------
# compute_tiered_cost
# ---------------------------------------------------------------------------


def test_tiered_cost_single_tier() -> None:
    tiers = [TierRate(limit_kwh=1000, rate_per_kwh=0.10)]
    assert compute_tiered_cost(500.0, tiers) == pytest.approx(50.0)


def test_tiered_cost_two_tiers_all_in_first() -> None:
    tiers = [
        TierRate(limit_kwh=500, rate_per_kwh=0.10),
        TierRate(limit_kwh=1000, rate_per_kwh=0.15),
    ]
    assert compute_tiered_cost(300.0, tiers) == pytest.approx(30.0)


def test_tiered_cost_two_tiers_spans_boundary() -> None:
    tiers = [
        TierRate(limit_kwh=500, rate_per_kwh=0.10),
        TierRate(limit_kwh=1000, rate_per_kwh=0.15),
    ]
    cost = compute_tiered_cost(700.0, tiers)
    assert cost == pytest.approx(500 * 0.10 + 200 * 0.15)


def test_tiered_cost_zero_kwh() -> None:
    tiers = [TierRate(limit_kwh=1000, rate_per_kwh=0.10)]
    assert compute_tiered_cost(0.0, tiers) == pytest.approx(0.0)


def test_tiered_cost_no_tiers() -> None:
    assert compute_tiered_cost(500.0, []) == pytest.approx(0.0)


def test_tiered_cost_negative_raises() -> None:
    tiers = [TierRate(limit_kwh=1000, rate_per_kwh=0.10)]
    with pytest.raises(ValueError):
        compute_tiered_cost(-1.0, tiers)


@pytest.mark.parametrize(
    "kwh,expected",
    [
        (100, 10.0),
        (500, 50.0),
        (501, 50.0 + 0.15),
        (1000, 500 * 0.10 + 500 * 0.15),
    ],
)
def test_tiered_cost_parametrized(kwh: float, expected: float) -> None:
    tiers = [
        TierRate(limit_kwh=500, rate_per_kwh=0.10),
        TierRate(limit_kwh=1500, rate_per_kwh=0.15),
    ]
    assert compute_tiered_cost(kwh, tiers) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# compute_demand_charge
# ---------------------------------------------------------------------------


def test_demand_charge_basic() -> None:
    assert compute_demand_charge(10.0, 5.0) == pytest.approx(50.0)


def test_demand_charge_zero_demand() -> None:
    assert compute_demand_charge(0.0, 10.0) == pytest.approx(0.0)


def test_demand_charge_zero_rate() -> None:
    assert compute_demand_charge(100.0, 0.0) == pytest.approx(0.0)


def test_demand_charge_negative_raises() -> None:
    with pytest.raises(ValueError):
        compute_demand_charge(-5.0, 10.0)


# ---------------------------------------------------------------------------
# compute_tou_cost
# ---------------------------------------------------------------------------


def test_tou_cost_all_off_peak() -> None:
    tou = TouRate(on_peak_rate=0.20, off_peak_rate=0.08, peak_start_hour=9, peak_end_hour=21)
    hourly = [1.0] * 9 + [0.0] * 12 + [1.0] * 3
    result = compute_tou_cost(hourly, tou)
    assert result["on_peak_kwh"] == pytest.approx(0.0)
    assert result["off_peak_kwh"] == pytest.approx(12.0)


def test_tou_cost_mixed() -> None:
    tou = TouRate(on_peak_rate=0.20, off_peak_rate=0.08, peak_start_hour=9, peak_end_hour=21)
    hourly = [0.0] * 9 + [2.0] * 12 + [0.0] * 3
    result = compute_tou_cost(hourly, tou)
    assert result["on_peak_kwh"] == pytest.approx(24.0)
    assert result["total_cost"] == pytest.approx(24.0 * 0.20)


def test_tou_cost_wrong_length_raises() -> None:
    tou = TouRate(on_peak_rate=0.20, off_peak_rate=0.08)
    with pytest.raises(ValueError, match="24 elements"):
        compute_tou_cost([1.0] * 10, tou)


def test_tou_cost_result_keys() -> None:
    tou = TouRate(on_peak_rate=0.20, off_peak_rate=0.08)
    result = compute_tou_cost([1.0] * 24, tou)
    assert set(result.keys()) == {
        "on_peak_kwh",
        "off_peak_kwh",
        "on_peak_cost",
        "off_peak_cost",
        "total_cost",
    }


# ---------------------------------------------------------------------------
# RateSchedule
# ---------------------------------------------------------------------------


def test_rate_schedule_monthly_bill_keys() -> None:
    schedule = RateSchedule(name="standard", fixed_charge=10.0)
    bill = schedule.monthly_bill(100.0)
    assert set(bill.keys()) == {"energy_charge", "demand_charge", "fixed_charge", "taxes", "total"}


def test_rate_schedule_monthly_bill_with_tiers() -> None:
    tiers = [TierRate(limit_kwh=1000, rate_per_kwh=0.10)]
    schedule = RateSchedule(name="tiered", tiers=tiers, fixed_charge=5.0, taxes_pct=10.0)
    bill = schedule.monthly_bill(500.0)
    assert bill["energy_charge"] == pytest.approx(50.0)
    assert bill["fixed_charge"] == pytest.approx(5.0)
    assert bill["taxes"] == pytest.approx(5.5)
    assert bill["total"] == pytest.approx(60.5)


def test_rate_schedule_demand_charge_included() -> None:
    schedule = RateSchedule(name="demand", demand_rate=5.0)
    bill = schedule.monthly_bill(100.0, peak_kw=10.0)
    assert bill["demand_charge"] == pytest.approx(50.0)
