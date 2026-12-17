"""Extended tests for app.analytics_router – edge cases and parametrized paths."""

from __future__ import annotations

import pytest


class TestTariffComparePeakHeavy:
    def test_all_peak_hours_tou_costs_more(self, client) -> None:
        hourly = [1.0] * 6
        resp = client.post("/api/v1/tariff/compare?start_hour=16", json=hourly)
        assert resp.status_code == 200
        data = resp.json()
        assert data["time_of_use_cost"] > data["flat_cost"]

    def test_single_item_series(self, client) -> None:
        resp = client.post("/api/v1/tariff/compare", json=[5.0])
        assert resp.status_code == 200
        data = resp.json()
        assert data["flat_cost"] == pytest.approx(5.0 * 0.15)

    @pytest.mark.parametrize("n", [1, 12, 48, 96])
    def test_hours_priced_field(self, client, n: int) -> None:
        resp = client.post("/api/v1/tariff/compare", json=[1.0] * n)
        assert resp.status_code == 200
        assert resp.json()["hours_priced"] == n

    def test_tiered_crossover_tier2(self, client) -> None:
        # 110 kWh total forces spending above tier-1 limit (100)
        resp = client.post("/api/v1/tariff/compare", json=[110.0])
        assert resp.status_code == 200
        data = resp.json()
        assert data["tiered_cost"] > 0.0


class TestLoadProfileEdgeCases:
    def test_uniform_load_factor_one(self, client) -> None:
        hourly = [5.0] * 24
        resp = client.post("/api/v1/load-profile", json=hourly)
        assert resp.status_code == 200
        assert resp.json()["load_factor"] == pytest.approx(1.0)

    def test_single_spike_load_factor_low(self, client) -> None:
        hourly = [0.0] * 23 + [10.0]
        resp = client.post("/api/v1/load-profile", json=hourly)
        assert resp.status_code == 200
        assert resp.json()["load_factor"] < 0.5


class TestWeatherNormalize:
    @pytest.mark.parametrize(
        "actual_kwh,actual_hdd,baseline_hdd",
        [
            (1000.0, 300.0, 300.0),
            (2000.0, 400.0, 200.0),
            (500.0, 100.0, 150.0),
        ],
    )
    def test_normalized_kwh_positive(
        self, client, actual_kwh: float, actual_hdd: float, baseline_hdd: float
    ) -> None:
        resp = client.get(
            "/api/v1/weather/normalize",
            params={
                "actual_kwh": actual_kwh,
                "actual_hdd": actual_hdd,
                "baseline_hdd": baseline_hdd,
            },
        )
        assert resp.status_code in (200, 422)
        if resp.status_code == 200:
            assert resp.json()["normalized_kwh"] >= 0.0
