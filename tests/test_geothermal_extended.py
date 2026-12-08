"""Extended tests for reservoir_volume_m3 in app.geothermal."""

from __future__ import annotations

import pytest

from app.geothermal import reservoir_volume_m3


class TestReservoirVolumeM3:
    def test_typical_reservoir(self) -> None:
        result = reservoir_volume_m3(10.0, 500.0, 0.15)
        expected = 10.0 * 1_000_000.0 * 500.0 * 0.15
        assert result == pytest.approx(expected, rel=1e-6)

    def test_zero_area_returns_zero(self) -> None:
        assert reservoir_volume_m3(0.0, 500.0, 0.15) == pytest.approx(0.0)

    def test_zero_thickness_returns_zero(self) -> None:
        assert reservoir_volume_m3(10.0, 0.0, 0.15) == pytest.approx(0.0)

    def test_negative_area_raises(self) -> None:
        with pytest.raises(ValueError):
            reservoir_volume_m3(-1.0, 500.0, 0.15)

    def test_zero_porosity_raises(self) -> None:
        with pytest.raises(ValueError):
            reservoir_volume_m3(10.0, 500.0, 0.0)

    def test_porosity_above_one_raises(self) -> None:
        with pytest.raises(ValueError):
            reservoir_volume_m3(10.0, 500.0, 1.5)

    def test_full_porosity_gives_total_volume(self) -> None:
        result = reservoir_volume_m3(1.0, 1000.0, 1.0)
        assert result == pytest.approx(1.0 * 1_000_000.0 * 1000.0, rel=1e-6)

    @pytest.mark.parametrize(
        "area,thick,porosity",
        [
            (5.0, 300.0, 0.10),
            (20.0, 800.0, 0.20),
            (1.0, 100.0, 0.05),
        ],
    )
    def test_parametrized(
        self, area: float, thick: float, porosity: float
    ) -> None:
        result = reservoir_volume_m3(area, thick, porosity)
        expected = area * 1_000_000.0 * thick * porosity
        assert result == pytest.approx(expected, rel=1e-5)
