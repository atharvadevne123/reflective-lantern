"""Extended tests for carbon_avoided_per_kwh in app.carbon."""

from __future__ import annotations

import pytest

from app.carbon import carbon_avoided_per_kwh


class TestCarbonAvoidedPerKwh:
    def test_renewable_cleaner_than_grid(self) -> None:
        result = carbon_avoided_per_kwh(0.02, 0.40)
        assert result == pytest.approx(0.38, rel=1e-5)

    def test_same_intensity_returns_zero(self) -> None:
        assert carbon_avoided_per_kwh(0.40, 0.40) == pytest.approx(0.0)

    def test_renewable_dirtier_returns_negative(self) -> None:
        result = carbon_avoided_per_kwh(0.50, 0.30)
        assert result < 0

    def test_zero_renewable_intensity(self) -> None:
        result = carbon_avoided_per_kwh(0.0, 0.40)
        assert result == pytest.approx(0.40, rel=1e-5)

    def test_negative_renewable_raises(self) -> None:
        with pytest.raises(ValueError):
            carbon_avoided_per_kwh(-0.01, 0.40)

    def test_negative_displaced_raises(self) -> None:
        with pytest.raises(ValueError):
            carbon_avoided_per_kwh(0.02, -0.10)

    @pytest.mark.parametrize(
        "renewable,displaced,expected",
        [
            (0.01, 0.37, 0.36),
            (0.05, 0.50, 0.45),
            (0.10, 0.10, 0.0),
        ],
    )
    def test_parametrized(
        self, renewable: float, displaced: float, expected: float
    ) -> None:
        assert carbon_avoided_per_kwh(renewable, displaced) == pytest.approx(
            expected, rel=1e-5
        )
