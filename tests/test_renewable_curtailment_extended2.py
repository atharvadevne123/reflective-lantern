"""Extended tests (batch 2) for app.renewable_curtailment."""

from __future__ import annotations

import pytest

from app.renewable_curtailment import (
    carbon_abatement_lost,
    curtailed_energy,
    curtailment_forecast_accuracy,
    curtailment_index,
)


class TestCurtailedEnergy:
    def test_no_curtailment_returns_zero(self) -> None:
        assert curtailed_energy(100.0, 100.0, 1.0) == pytest.approx(0.0)

    def test_full_curtailment_returns_all(self) -> None:
        assert curtailed_energy(100.0, 0.0, 1.0) == pytest.approx(100.0)

    def test_proportional_to_duration(self) -> None:
        e1 = curtailed_energy(100.0, 50.0, 1.0)
        e2 = curtailed_energy(100.0, 50.0, 2.0)
        assert e2 == pytest.approx(2 * e1)

    def test_dispatched_above_available_zero(self) -> None:
        result = curtailed_energy(100.0, 150.0, 1.0)
        assert result == pytest.approx(0.0)


class TestCurtailmentIndex:
    def test_no_curtailment_zero_index(self) -> None:
        assert curtailment_index(0.0, 100.0) == pytest.approx(0.0)

    def test_full_curtailment_one_index(self) -> None:
        assert curtailment_index(100.0, 100.0) == pytest.approx(1.0)

    def test_proportional(self) -> None:
        assert curtailment_index(50.0, 100.0) == pytest.approx(0.5)

    def test_zero_available_raises_or_zero(self) -> None:
        try:
            result = curtailment_index(0.0, 0.0)
            assert result == pytest.approx(0.0)
        except (ValueError, ZeroDivisionError):
            pass


class TestCarbonAbatementLost:
    def test_zero_curtailed_zero_lost(self) -> None:
        assert carbon_abatement_lost(0.0) == pytest.approx(0.0)

    def test_proportional_to_curtailed(self) -> None:
        a1 = carbon_abatement_lost(100.0)
        a2 = carbon_abatement_lost(200.0)
        assert a2 == pytest.approx(2 * a1)

    def test_proportional_to_intensity(self) -> None:
        a1 = carbon_abatement_lost(100.0, carbon_intensity_kg_per_kwh=0.2)
        a2 = carbon_abatement_lost(100.0, carbon_intensity_kg_per_kwh=0.4)
        assert a2 == pytest.approx(2 * a1)


class TestCurtailmentForecastAccuracy:
    def test_perfect_forecast_one(self) -> None:
        assert curtailment_forecast_accuracy(100.0, 100.0) == pytest.approx(100.0)

    def test_zero_actual_raises_or_handles(self) -> None:
        try:
            result = curtailment_forecast_accuracy(0.0, 0.0)
            assert result >= 0.0
        except (ValueError, ZeroDivisionError):
            pass

    def test_overforecast_less_than_one(self) -> None:
        result = curtailment_forecast_accuracy(200.0, 100.0)
        assert result <= 100.0
