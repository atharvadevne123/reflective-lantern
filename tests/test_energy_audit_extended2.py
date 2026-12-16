"""Extended tests (batch 2) for app.energy_audit."""
import pytest

from app.energy_audit import audit_savings_estimate, end_use_percentage, energy_use_intensity, opportunity_payback


class TestEnergyUseIntensity:
    def test_known_value(self) -> None:
        # 10000 kWh / 100 m2 = 100 kWh/m2
        assert energy_use_intensity(10000.0, 100.0) == pytest.approx(100.0)

    def test_proportional_to_energy(self) -> None:
        e1 = energy_use_intensity(5000.0, 100.0)
        e2 = energy_use_intensity(10000.0, 100.0)
        assert e2 == pytest.approx(2 * e1)

    def test_larger_area_lower_eui(self) -> None:
        e1 = energy_use_intensity(10000.0, 100.0)
        e2 = energy_use_intensity(10000.0, 200.0)
        assert e2 == pytest.approx(e1 / 2)

    def test_zero_area_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            energy_use_intensity(10000.0, 0.0)


class TestOpportunityPayback:
    def test_known_value(self) -> None:
        # 1000 / 200 = 5 years
        assert opportunity_payback(200.0, 1000.0) == pytest.approx(5.0)

    def test_higher_savings_shorter_payback(self) -> None:
        p1 = opportunity_payback(100.0, 1000.0)
        p2 = opportunity_payback(200.0, 1000.0)
        assert p2 < p1

    def test_zero_savings_raises_or_inf(self) -> None:
        import math
        try:
            result = opportunity_payback(0.0, 1000.0)
            assert math.isinf(result)
        except (ValueError, ZeroDivisionError):
            pass

    def test_proportional_to_cost(self) -> None:
        p1 = opportunity_payback(100.0, 1000.0)
        p2 = opportunity_payback(100.0, 2000.0)
        assert p2 == pytest.approx(2 * p1)


class TestEndUsePercentage:
    def test_full_share(self) -> None:
        assert end_use_percentage(100.0, 100.0) == pytest.approx(100.0)

    def test_half_share(self) -> None:
        assert end_use_percentage(50.0, 100.0) == pytest.approx(50.0)

    def test_zero_end_use_zero_pct(self) -> None:
        assert end_use_percentage(0.0, 100.0) == pytest.approx(0.0)

    def test_proportional_to_end_use(self) -> None:
        p1 = end_use_percentage(20.0, 200.0)
        p2 = end_use_percentage(40.0, 200.0)
        assert p2 == pytest.approx(2 * p1)
