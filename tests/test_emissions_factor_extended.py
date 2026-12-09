"""Extended tests for marginal_emissions_factor in app.emissions_factor."""

from __future__ import annotations

import pytest

from app.emissions_factor import marginal_emissions_factor


class TestMarginalEmissionsFactor:
    def test_zero_renewables_returns_base(self) -> None:
        assert marginal_emissions_factor(0.233, 0.0) == pytest.approx(0.233)

    def test_fifty_pct_returns_base(self) -> None:
        assert marginal_emissions_factor(0.233, 50.0) == pytest.approx(0.233)

    def test_hundred_pct_doubles_base(self) -> None:
        assert marginal_emissions_factor(0.233, 100.0) == pytest.approx(0.466)

    def test_seventy_five_pct_scales_correctly(self) -> None:
        result = marginal_emissions_factor(0.4, 75.0)
        assert result == pytest.approx(0.4 * 1.5, rel=1e-5)

    def test_negative_base_raises(self) -> None:
        with pytest.raises(ValueError):
            marginal_emissions_factor(-0.1, 50.0)

    def test_penetration_above_100_raises(self) -> None:
        with pytest.raises(ValueError):
            marginal_emissions_factor(0.233, 101.0)

    def test_penetration_below_0_raises(self) -> None:
        with pytest.raises(ValueError):
            marginal_emissions_factor(0.233, -1.0)

    def test_zero_base_returns_zero(self) -> None:
        assert marginal_emissions_factor(0.0, 80.0) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "base,pct,expected",
        [
            (0.1, 0.0, 0.1),
            (0.2, 50.0, 0.2),
            (0.3, 100.0, 0.6),
        ],
    )
    def test_parametrized(self, base: float, pct: float, expected: float) -> None:
        assert marginal_emissions_factor(base, pct) == pytest.approx(expected, rel=1e-5)
