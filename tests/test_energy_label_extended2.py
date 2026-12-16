"""Extended tests (batch 2) for app.energy_label."""
import pytest

from app.energy_label import classify_eui, compute_eui, label_comparison


class TestComputeEui:
    def test_basic_calculation(self) -> None:
        # 10000 kWh / 100 m2 = 100 kWh/m2
        assert compute_eui(10000.0, 100.0) == pytest.approx(100.0)

    def test_proportional_to_consumption(self) -> None:
        e1 = compute_eui(5000.0, 100.0)
        e2 = compute_eui(10000.0, 100.0)
        assert e2 == pytest.approx(2 * e1)

    def test_larger_area_lower_eui(self) -> None:
        e1 = compute_eui(10000.0, 100.0)
        e2 = compute_eui(10000.0, 200.0)
        assert e2 < e1

    def test_zero_area_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            compute_eui(10000.0, 0.0)


class TestClassifyEui:
    def test_low_eui_good_label(self) -> None:
        label = classify_eui(50.0)
        assert label in {"A++", "A+", "A", "B"}

    def test_high_eui_poor_label(self) -> None:
        label = classify_eui(500.0)
        assert label in {"E", "F", "G"}

    def test_returns_string(self) -> None:
        assert isinstance(classify_eui(150.0), str)

    def test_different_euis_may_differ(self) -> None:
        label_low = classify_eui(50.0)
        label_high = classify_eui(300.0)
        # We just check they're both valid strings
        assert isinstance(label_low, str)
        assert isinstance(label_high, str)


class TestLabelComparison:
    def test_a_better_than_g(self) -> None:
        result = label_comparison("A", "G")
        assert result < 0

    def test_equal_labels_zero(self) -> None:
        assert label_comparison("B", "B") == 0

    def test_g_worse_than_a(self) -> None:
        result = label_comparison("G", "A")
        assert result > 0

    def test_b_better_than_c(self) -> None:
        result = label_comparison("B", "C")
        assert result < 0
