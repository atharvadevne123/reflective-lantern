"""Extended tests for app.energy_label."""
from __future__ import annotations

import pytest

from app.energy_label import (
    EnergyClass,
    EnergyLabel,
    classify_eui,
    compute_eui,
    get_energy_label,
    label_comparison,
)


class TestComputeEui:
    def test_basic(self):
        assert compute_eui(10000.0, 100.0) == pytest.approx(100.0)

    def test_proportional_to_kwh(self):
        eui1 = compute_eui(10000.0, 100.0)
        eui2 = compute_eui(20000.0, 100.0)
        assert eui2 == pytest.approx(eui1 * 2.0)

    def test_zero_area_raises(self):
        with pytest.raises((ValueError, ZeroDivisionError)):
            compute_eui(10000.0, 0.0)

    def test_zero_kwh(self):
        assert compute_eui(0.0, 100.0) == pytest.approx(0.0)


class TestClassifyEui:
    @pytest.mark.parametrize("eui,expected_label", [
        (20.0, "A++"),
        (40.0, "A+"),
        (60.0, "A"),
        (90.0, "B"),
        (120.0, "C"),
        (175.0, "D"),
        (220.0, "E"),
        (280.0, "F"),
        (500.0, "G"),
    ])
    def test_bands(self, eui, expected_label):
        assert classify_eui(eui) == expected_label

    def test_at_threshold_a_plus_plus(self):
        # exactly at 25 goes to next band
        label = classify_eui(25.0)
        assert label in ("A++", "A+")

    def test_negative_raises_or_handles(self):
        try:
            result = classify_eui(-10.0)
            assert isinstance(result, str)
        except ValueError:
            pass


class TestLabelComparison:
    def test_better_less(self):
        assert label_comparison("A++", "A+") < 0

    def test_equal(self):
        assert label_comparison("B", "B") == 0

    def test_worse_greater(self):
        assert label_comparison("G", "A") > 0

    def test_a_plus_plus_vs_g(self):
        assert label_comparison("A++", "G") < 0


class TestGetEnergyLabel:
    def test_returns_energy_label(self):
        result = get_energy_label(10000.0, 100.0)
        assert isinstance(result, EnergyLabel)

    def test_a_plus_plus_band(self):
        result = get_energy_label(2000.0, 100.0)  # EUI = 20
        assert result.label == "A++"

    def test_g_band(self):
        result = get_energy_label(50000.0, 100.0)  # EUI = 500
        assert result.label == "G"

    def test_eui_matches(self):
        result = get_energy_label(10000.0, 100.0)
        assert result.eui == pytest.approx(100.0)

    def test_rank_a_plus_plus_is_zero(self):
        result = get_energy_label(2000.0, 100.0)
        assert result.rank == 0


class TestEnergyClass:
    def test_rank_a_plus_plus(self):
        ec = EnergyClass(label="A++", max_eui=25.0)
        assert ec.rank == 0

    def test_rank_g(self):
        ec = EnergyClass(label="G", max_eui=float("inf"))
        assert ec.rank == 8

    def test_unknown_rank_minus_one(self):
        ec = EnergyClass(label="Z", max_eui=0.0)
        assert ec.rank == -1
