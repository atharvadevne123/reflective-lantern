"""Extended tests for turbine_noise_db in app.wind_power."""

from __future__ import annotations

import pytest

from app.wind_power import turbine_noise_db


class TestTurbineNoiseDb:
    def test_at_reference_speed_returns_reference_noise(self) -> None:
        assert turbine_noise_db(8.0, 100.0, 8.0) == pytest.approx(100.0, rel=1e-4)

    def test_zero_wind_speed_returns_zero(self) -> None:
        assert turbine_noise_db(0.0) == 0.0

    def test_higher_speed_gives_more_noise(self) -> None:
        low = turbine_noise_db(5.0)
        high = turbine_noise_db(10.0)
        assert high > low

    def test_negative_wind_speed_raises(self) -> None:
        with pytest.raises(ValueError):
            turbine_noise_db(-1.0)

    def test_zero_reference_speed_raises(self) -> None:
        with pytest.raises(ValueError):
            turbine_noise_db(8.0, reference_speed_m_per_s=0.0)

    def test_negative_reference_noise_raises(self) -> None:
        with pytest.raises(ValueError):
            turbine_noise_db(8.0, reference_noise_db=-5.0)

    @pytest.mark.parametrize(
        "speed,ref_noise,ref_speed,exp,approx_expected",
        [
            (8.0, 100.0, 8.0, 1.5, 100.0),
            (4.0, 100.0, 8.0, 1.5, 100.0 * (0.5**1.5)),
            (16.0, 100.0, 8.0, 1.5, 100.0 * (2.0**1.5)),
        ],
    )
    def test_parametrized(
        self,
        speed: float,
        ref_noise: float,
        ref_speed: float,
        exp: float,
        approx_expected: float,
    ) -> None:
        result = turbine_noise_db(speed, ref_noise, ref_speed, exp)
        assert result == pytest.approx(approx_expected, rel=1e-4)
