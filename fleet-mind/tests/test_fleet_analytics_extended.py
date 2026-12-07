"""Extended tests for fleet-mind app/fleet_analytics.py."""

from __future__ import annotations

import pytest

from app.fleet_analytics import (
    VehicleSummary,
    cost_per_km,
    efficiency_distribution,
    fleet_uptime,
    top_anomaly_vehicles,
    total_maintenance_cost,
)


def _summary(
    vehicle_id: str = "V1",
    odometer_km: float = 50000.0,
    maintenance_cost_ytd: float = 1000.0,
    uptime_fraction: float = 0.95,
    anomaly_count: int = 3,
    fuel_efficiency_l_per_100km: float = 8.0,
) -> VehicleSummary:
    return VehicleSummary(
        vehicle_id=vehicle_id,
        odometer_km=odometer_km,
        maintenance_cost_ytd=maintenance_cost_ytd,
        uptime_fraction=uptime_fraction,
        anomaly_count=anomaly_count,
        fuel_efficiency_l_per_100km=fuel_efficiency_l_per_100km,
    )


class TestFleetUptimeExtended:
    def test_empty_returns_zero(self) -> None:
        assert fleet_uptime([]) == pytest.approx(0.0)

    def test_single_vehicle(self) -> None:
        assert fleet_uptime([_summary(uptime_fraction=0.9)]) == pytest.approx(0.9)

    def test_average_of_multiple(self) -> None:
        summaries = [_summary(uptime_fraction=0.8), _summary(uptime_fraction=1.0)]
        assert fleet_uptime(summaries) == pytest.approx(0.9)

    def test_all_full_uptime(self) -> None:
        summaries = [_summary(uptime_fraction=1.0) for _ in range(5)]
        assert fleet_uptime(summaries) == pytest.approx(1.0)


class TestTotalMaintenanceCostExtended:
    def test_empty_returns_zero(self) -> None:
        assert total_maintenance_cost([]) == pytest.approx(0.0)

    def test_single_vehicle(self) -> None:
        assert total_maintenance_cost([_summary(maintenance_cost_ytd=500.0)]) == pytest.approx(
            500.0
        )

    def test_sum_of_multiple(self) -> None:
        summaries = [_summary(maintenance_cost_ytd=300.0), _summary(maintenance_cost_ytd=700.0)]
        assert total_maintenance_cost(summaries) == pytest.approx(1000.0)


class TestCostPerKmExtended:
    def test_empty_returns_zero(self) -> None:
        assert cost_per_km([]) == pytest.approx(0.0)

    def test_zero_km_returns_zero(self) -> None:
        s = _summary(odometer_km=0.0, maintenance_cost_ytd=500.0)
        assert cost_per_km([s]) == pytest.approx(0.0)

    def test_simple_calculation(self) -> None:
        s = _summary(odometer_km=10000.0, maintenance_cost_ytd=1000.0)
        assert cost_per_km([s]) == pytest.approx(0.1)

    def test_multiple_vehicles(self) -> None:
        summaries = [
            _summary(vehicle_id="A", odometer_km=10000.0, maintenance_cost_ytd=1000.0),
            _summary(vehicle_id="B", odometer_km=10000.0, maintenance_cost_ytd=1000.0),
        ]
        assert cost_per_km(summaries) == pytest.approx(0.1)


class TestTopAnomalyVehiclesExtended:
    def test_empty_returns_empty(self) -> None:
        assert top_anomaly_vehicles([]) == []

    def test_top_n_returned(self) -> None:
        summaries = [_summary(vehicle_id=str(i), anomaly_count=i) for i in range(10)]
        result = top_anomaly_vehicles(summaries, n=3)
        assert len(result) == 3

    def test_sorted_by_anomaly_count_descending(self) -> None:
        summaries = [
            _summary(vehicle_id="A", anomaly_count=1),
            _summary(vehicle_id="B", anomaly_count=5),
            _summary(vehicle_id="C", anomaly_count=3),
        ]
        result = top_anomaly_vehicles(summaries, n=3)
        counts = [s.anomaly_count for s in result]
        assert counts == sorted(counts, reverse=True)

    def test_first_has_highest_anomaly_count(self) -> None:
        summaries = [
            _summary(vehicle_id="A", anomaly_count=10),
            _summary(vehicle_id="B", anomaly_count=2),
        ]
        result = top_anomaly_vehicles(summaries, n=2)
        assert result[0].vehicle_id == "A"


class TestEfficiencyDistributionExtended:
    def test_empty_all_zeros(self) -> None:
        result = efficiency_distribution([])
        assert all(v == 0 for v in result.values())

    def test_has_all_bands(self) -> None:
        result = efficiency_distribution([])
        for band in ("<6", "6-9", "9-12", ">12"):
            assert band in result

    def test_low_efficiency_in_lt6_band(self) -> None:
        s = _summary(fuel_efficiency_l_per_100km=4.0)
        result = efficiency_distribution([s])
        assert result["<6"] == 1

    def test_mid_efficiency_in_6_9_band(self) -> None:
        s = _summary(fuel_efficiency_l_per_100km=7.0)
        result = efficiency_distribution([s])
        assert result["6-9"] == 1

    def test_9_to_12_band(self) -> None:
        s = _summary(fuel_efficiency_l_per_100km=10.0)
        result = efficiency_distribution([s])
        assert result["9-12"] == 1

    def test_high_efficiency_in_gt12_band(self) -> None:
        s = _summary(fuel_efficiency_l_per_100km=15.0)
        result = efficiency_distribution([s])
        assert result[">12"] == 1

    def test_counts_sum_to_total(self) -> None:
        summaries = [_summary(fuel_efficiency_l_per_100km=float(i)) for i in range(1, 16)]
        result = efficiency_distribution(summaries)
        assert sum(result.values()) == len(summaries)
