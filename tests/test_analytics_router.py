"""Tests for analytics router endpoints."""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Tariff Compare
# ---------------------------------------------------------------------------


def test_tariff_compare_flat_vs_tou(client) -> None:
    hourly = [1.0] * 24
    resp = client.post("/api/v1/tariff/compare", json=hourly)
    assert resp.status_code == 200
    data = resp.json()
    assert "flat_cost" in data
    assert "time_of_use_cost" in data
    assert "tiered_cost" in data
    assert "cheapest_scheme" in data


def test_tariff_compare_empty_series(client) -> None:
    resp = client.post("/api/v1/tariff/compare", json=[])
    assert resp.status_code == 422


def test_tariff_compare_negative_value(client) -> None:
    resp = client.post("/api/v1/tariff/compare", json=[-1.0, 2.0])
    assert resp.status_code == 422


def test_tariff_compare_cheapest_scheme_valid(client) -> None:
    hourly = [0.5] * 24
    resp = client.post("/api/v1/tariff/compare", json=hourly)
    assert resp.json()["cheapest_scheme"] in ("flat", "time_of_use", "tiered")


@pytest.mark.parametrize("start_hour", [0, 6, 12, 18, 23])
def test_tariff_compare_start_hours(client, start_hour) -> None:
    hourly = [2.0] * 24
    resp = client.post(f"/api/v1/tariff/compare?start_hour={start_hour}", json=hourly)
    assert resp.status_code == 200
    assert resp.json()["hours_priced"] == 24


def test_tariff_compare_zero_consumption(client) -> None:
    hourly = [0.0] * 24
    resp = client.post("/api/v1/tariff/compare", json=hourly)
    assert resp.status_code == 200
    data = resp.json()
    assert data["flat_cost"] == 0.0
    assert data["time_of_use_cost"] == 0.0
    assert data["tiered_cost"] == 0.0


# ---------------------------------------------------------------------------
# Load Profile
# ---------------------------------------------------------------------------


def test_load_profile_basic(client) -> None:
    hourly = [float(i % 10 + 1) for i in range(24)]
    resp = client.post("/api/v1/load-profile", json=hourly)
    assert resp.status_code == 200
    data = resp.json()
    assert "peak_kw" in data
    assert "off_peak_avg_kw" in data
    assert "load_factor" in data


def test_load_profile_load_factor_range(client) -> None:
    hourly = [5.0] * 24
    resp = client.post("/api/v1/load-profile", json=hourly)
    data = resp.json()
    assert 0.0 <= data["load_factor"] <= 1.0


def test_load_profile_empty(client) -> None:
    resp = client.post("/api/v1/load-profile", json=[])
    assert resp.status_code in (200, 422)


# ---------------------------------------------------------------------------
# Weather Normalize
# ---------------------------------------------------------------------------


def test_weather_normalize_basic(client) -> None:
    resp = client.get(
        "/api/v1/weather/normalize",
        params={"actual_kwh": 1000.0, "actual_hdd": 300.0, "baseline_hdd": 350.0},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "normalized_kwh" in data


def test_weather_normalize_zero_hdd(client) -> None:
    resp = client.get(
        "/api/v1/weather/normalize",
        params={"actual_kwh": 1000.0, "actual_hdd": 0.0, "baseline_hdd": 350.0},
    )
    assert resp.status_code in (200, 422)


# ---------------------------------------------------------------------------
# Power Quality
# ---------------------------------------------------------------------------


def test_power_quality_good_pf(client) -> None:
    resp = client.get(
        "/api/v1/power-quality",
        params={
            "real_power_kw": 100.0,
            "reactive_power_kvar": 20.0,
            "phase_voltages": [230.0, 231.0, 229.0],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "power_factor" in data
    assert "power_factor_rating" in data
    assert data["power_factor_rating"] in ("good", "poor")


def test_power_quality_imbalance_field(client) -> None:
    resp = client.get(
        "/api/v1/power-quality",
        params={
            "real_power_kw": 50.0,
            "reactive_power_kvar": 50.0,
            "phase_voltages": [220.0, 240.0, 230.0],
        },
    )
    assert resp.status_code == 200
    assert "imbalance_pct" in resp.json()


def test_power_quality_correction_no_improvement_needed(client) -> None:
    resp = client.get(
        "/api/v1/power-quality/correction",
        params={
            "real_power_kw": 100.0,
            "current_power_factor": 0.97,
            "target_power_factor": 0.95,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["required_kvar"] == 0.0


def test_power_quality_correction_needs_improvement(client) -> None:
    resp = client.get(
        "/api/v1/power-quality/correction",
        params={
            "real_power_kw": 100.0,
            "current_power_factor": 0.75,
            "target_power_factor": 0.95,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["required_kvar"] > 0.0


# ---------------------------------------------------------------------------
# Solar
# ---------------------------------------------------------------------------


def test_solar_economics_basic(client) -> None:
    payload = {
        "generation_hourly_kwh": [0.5] * 24,
        "consumption_hourly_kwh": [0.3] * 24,
    }
    resp = client.post("/api/v1/solar/economics", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "self_consumed_kwh" in data
    assert "exported_kwh" in data
    assert "total_benefit" in data


def test_solar_economics_mismatched_lengths(client) -> None:
    payload = {
        "generation_hourly_kwh": [0.5] * 24,
        "consumption_hourly_kwh": [0.3] * 12,
    }
    resp = client.post("/api/v1/solar/economics", json=payload)
    assert resp.status_code == 422


def test_solar_payback_repays(client) -> None:
    resp = client.get(
        "/api/v1/solar/payback",
        params={"system_cost": 5000.0, "annual_benefit": 500.0},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["repays_within_lifetime"] is True
    assert data["payback_years"] == 10.0


def test_solar_payback_zero_benefit(client) -> None:
    resp = client.get(
        "/api/v1/solar/payback",
        params={"system_cost": 5000.0, "annual_benefit": 0.0},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["repays_within_lifetime"] is False
    assert data["payback_years"] is None


# ---------------------------------------------------------------------------
# Battery
# ---------------------------------------------------------------------------


def test_battery_peak_shave_target_met(client) -> None:
    hourly = [3.0] * 20 + [10.0] * 4
    resp = client.post(
        "/api/v1/battery/peak-shave",
        params={
            "capacity_kwh": 20.0,
            "max_charge_kw": 5.0,
            "max_discharge_kw": 5.0,
            "target_peak_kw": 5.0,
        },
        json=hourly,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "peak_after_kw" in data
    assert "peak_reduction_kw" in data


def test_battery_sizing_basic(client) -> None:
    hourly = [3.0] * 20 + [8.0] * 4
    resp = client.post(
        "/api/v1/battery/sizing",
        params={"target_peak_kw": 5.0},
        json=hourly,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["required_usable_kwh"] > 0.0


# ---------------------------------------------------------------------------
# Cohort Benchmark
# ---------------------------------------------------------------------------


def test_cohort_benchmark_grade_a(client) -> None:
    cohort = list(range(100, 200))
    resp = client.post(
        "/api/v1/benchmark/cohort",
        params={"annual_kwh": 5000.0, "floor_area_m2": 200.0},
        json=cohort,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grade"] in ("A", "B", "C", "D", "F")
    assert "percentile_rank" in data


def test_cohort_benchmark_too_small_cohort(client) -> None:
    resp = client.post(
        "/api/v1/benchmark/cohort",
        params={"annual_kwh": 5000.0, "floor_area_m2": 200.0},
        json=[100.0, 150.0],
    )
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "annual_kwh,floor_area_m2",
    [
        (1000.0, 50.0),
        (10000.0, 500.0),
        (50000.0, 2000.0),
    ],
)
def test_cohort_benchmark_various_sizes(client, annual_kwh, floor_area_m2) -> None:
    cohort = [float(i) for i in range(10, 110)]
    resp = client.post(
        "/api/v1/benchmark/cohort",
        params={"annual_kwh": annual_kwh, "floor_area_m2": floor_area_m2},
        json=cohort,
    )
    assert resp.status_code == 200
    assert resp.json()["cohort_size"] == 100
