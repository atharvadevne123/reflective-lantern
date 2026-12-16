"""Extended tests for baseline_calculator module."""
import pytest

from app.baseline_calculator import (
    adjusted_baseline,
    energy_savings,
    mean_baseline,
    normalised_savings_percent,
)


class TestMeanBaseline:
    def test_simple_mean(self):
        assert mean_baseline([100.0, 200.0, 300.0]) == pytest.approx(200.0)

    def test_uniform_values(self):
        assert mean_baseline([50.0, 50.0, 50.0]) == pytest.approx(50.0)

    def test_single_value(self):
        assert mean_baseline([75.0]) == pytest.approx(75.0)


class TestEnergySavings:
    def test_positive_savings(self):
        assert energy_savings(200.0, 150.0) == pytest.approx(50.0)

    def test_zero_savings(self):
        assert energy_savings(100.0, 100.0) == pytest.approx(0.0)

    def test_negative_savings(self):
        assert energy_savings(100.0, 120.0) == pytest.approx(-20.0)


class TestNormalisedSavingsPercent:
    def test_twenty_five_percent(self):
        assert normalised_savings_percent(200.0, 150.0) == pytest.approx(25.0)

    def test_zero_savings(self):
        assert normalised_savings_percent(200.0, 200.0) == pytest.approx(0.0)

    def test_hundred_percent(self):
        assert normalised_savings_percent(100.0, 0.0) == pytest.approx(100.0)


class TestAdjustedBaseline:
    def test_linear_calculation(self):
        assert adjusted_baseline(100.0, 2.0, 50.0) == pytest.approx(200.0)

    def test_zero_slope(self):
        assert adjusted_baseline(100.0, 0.0, 999.0) == pytest.approx(100.0)

    def test_zero_x(self):
        assert adjusted_baseline(50.0, 5.0, 0.0) == pytest.approx(50.0)
