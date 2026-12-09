"""Extended tests for degradation_adjusted_output_kwh in app.solar."""

from __future__ import annotations

import pytest

from app.solar import degradation_adjusted_output_kwh


class TestDegradationAdjustedOutputKwh:
    def test_year_one_returns_first_year_kwh(self) -> None:
        assert degradation_adjusted_output_kwh(10_000.0, 1) == 10_000.0

    def test_year_two_applies_one_degradation_step(self) -> None:
        result = degradation_adjusted_output_kwh(10_000.0, 2, 0.005)
        assert result == pytest.approx(9_950.0, rel=1e-4)

    def test_year_ten_compounded(self) -> None:
        result = degradation_adjusted_output_kwh(10_000.0, 10, 0.005)
        expected = 10_000.0 * (0.995**9)
        assert result == pytest.approx(expected, rel=1e-4)

    @pytest.mark.parametrize(
        "kwh,year,rate,expected",
        [
            (5_000.0, 1, 0.01, 5_000.0),
            (5_000.0, 2, 0.01, 4_950.0),
            (5_000.0, 3, 0.02, 5_000.0 * 0.98**2),
            (0.0, 5, 0.005, 0.0),
        ],
    )
    def test_parametrized(
        self,
        kwh: float,
        year: int,
        rate: float,
        expected: float,
    ) -> None:
        assert degradation_adjusted_output_kwh(kwh, year, rate) == pytest.approx(
            expected, rel=1e-4
        )

    def test_negative_kwh_raises(self) -> None:
        with pytest.raises(ValueError):
            degradation_adjusted_output_kwh(-1.0, 1)

    def test_year_zero_raises(self) -> None:
        with pytest.raises(ValueError):
            degradation_adjusted_output_kwh(1000.0, 0)

    def test_invalid_degradation_rate_raises(self) -> None:
        with pytest.raises(ValueError):
            degradation_adjusted_output_kwh(1000.0, 1, 1.5)

    def test_zero_degradation_rate_no_loss(self) -> None:
        assert degradation_adjusted_output_kwh(8_000.0, 25, 0.0) == pytest.approx(
            8_000.0, rel=1e-6
        )
