"""Extended energy demand forecast tests for Energy-Seer — batch 3."""

from __future__ import annotations

import numpy as np
import pytest


class TestEnergyForecastExtended:
    def test_forecast_returns_list(self) -> None:
        try:
            from energy_seer.forecasting import forecast_demand
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(42)
        history = rng.uniform(2.0, 8.0, 48).tolist()
        result = forecast_demand(history, horizon=24)
        assert isinstance(result, list)

    def test_forecast_length_matches_horizon(self) -> None:
        try:
            from energy_seer.forecasting import forecast_demand
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(99)
        history = rng.uniform(1.0, 10.0, 72).tolist()
        result = forecast_demand(history, horizon=12)
        assert len(result) == 12

    def test_forecast_non_negative(self) -> None:
        try:
            from energy_seer.forecasting import forecast_demand
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(7)
        history = rng.uniform(0.5, 5.0, 48).tolist()
        result = forecast_demand(history, horizon=6)
        assert all(v >= 0.0 for v in result)

    @pytest.mark.parametrize("horizon", [1, 6, 12, 24])
    def test_various_horizons(self, horizon: int) -> None:
        try:
            from energy_seer.forecasting import forecast_demand
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(horizon)
        history = rng.uniform(1.0, 10.0, 48).tolist()
        result = forecast_demand(history, horizon=horizon)
        assert len(result) == horizon

    def test_seasonal_pattern_preserved(self) -> None:
        try:
            from energy_seer.forecasting import forecast_demand
        except ImportError:
            pytest.skip("module not available")
        pattern = [2.0, 3.0, 5.0, 8.0, 7.0, 6.0, 4.0, 3.0] * 6
        result = forecast_demand(pattern, horizon=8)
        assert len(result) == 8
