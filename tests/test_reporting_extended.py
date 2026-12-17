"""Extended tests for app/reporting.py."""

from __future__ import annotations

import pytest

from app.reporting import (
    consumption_delta,
    energy_efficiency_grade,
    estimate_savings,
    format_kwh,
    peak_demand_report,
)


def test_estimate_savings_basic():
    result = estimate_savings([80.0, 90.0], [100.0, 100.0])
    assert result["total_saved_kwh"] == pytest.approx(30.0, abs=0.01)
    assert result["savings_pct"] == pytest.approx(15.0, abs=0.1)


def test_estimate_savings_includes_cost():
    result = estimate_savings([0.0], [10.0], tariff_per_kwh=0.20)
    assert result["total_saved_cost"] == pytest.approx(2.0, abs=0.001)


def test_estimate_savings_length_mismatch_raises():
    with pytest.raises(ValueError):
        estimate_savings([1.0, 2.0], [1.0])


def test_peak_demand_report_basic():
    readings = [1.0] * 23 + [10.0]
    report = peak_demand_report(readings)
    assert report["peak_hour"] == 23
    assert report["peak_kwh"] == pytest.approx(10.0, abs=0.001)
    assert report["demand_factor"] > 1.0


def test_peak_demand_report_empty_raises():
    with pytest.raises(ValueError):
        peak_demand_report([])


def test_energy_efficiency_grade_a_plus():
    assert energy_efficiency_grade(70.0, 100.0) == "A+"


def test_energy_efficiency_grade_f_for_zero_baseline():
    assert energy_efficiency_grade(50.0, 0.0) == "F"


def test_format_kwh_wh():
    assert "Wh" in format_kwh(0.5)


def test_format_kwh_mwh():
    assert "MWh" in format_kwh(2000.0)


def test_format_kwh_kwh():
    assert "kWh" in format_kwh(500.0)


def test_format_kwh_negative_raises():
    with pytest.raises(ValueError):
        format_kwh(-1.0)


def test_consumption_delta_positive():
    assert consumption_delta(100.0, 110.0) == pytest.approx(10.0)


def test_consumption_delta_negative():
    assert consumption_delta(110.0, 100.0) == pytest.approx(-10.0)
