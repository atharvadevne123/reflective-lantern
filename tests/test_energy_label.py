"""Tests for the energy_label module."""

from __future__ import annotations

import pytest

from app.energy_label import (
    EnergyLabel,
    classify_eui,
    compute_eui,
    get_energy_label,
    label_comparison,
)

# ---------------------------------------------------------------------------
# compute_eui
# ---------------------------------------------------------------------------


def test_compute_eui_basic() -> None:
    assert compute_eui(10000.0, 100.0) == pytest.approx(100.0)


def test_compute_eui_zero_area_raises() -> None:
    with pytest.raises(ValueError):
        compute_eui(5000.0, 0.0)


def test_compute_eui_negative_area_raises() -> None:
    with pytest.raises(ValueError):
        compute_eui(5000.0, -50.0)


@pytest.mark.parametrize(
    "annual_kwh,area_m2,expected_eui",
    [
        (5000.0, 100.0, 50.0),
        (7500.0, 50.0, 150.0),
        (0.0, 200.0, 0.0),
    ],
)
def test_compute_eui_parametrized(annual_kwh: float, area_m2: float, expected_eui: float) -> None:
    assert compute_eui(annual_kwh, area_m2) == pytest.approx(expected_eui)


# ---------------------------------------------------------------------------
# classify_eui
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "eui,expected_label",
    [
        (10.0, "A++"),
        (30.0, "A+"),
        (60.0, "A"),
        (80.0, "B"),
        (120.0, "C"),
        (180.0, "D"),
        (220.0, "E"),
        (280.0, "F"),
        (400.0, "G"),
    ],
)
def test_classify_eui_parametrized(eui: float, expected_label: str) -> None:
    assert classify_eui(eui) == expected_label


def test_classify_eui_zero_is_aplus_plus() -> None:
    assert classify_eui(0.0) == "A++"


def test_classify_eui_very_high_is_g() -> None:
    assert classify_eui(99999.0) == "G"


# ---------------------------------------------------------------------------
# label_comparison
# ---------------------------------------------------------------------------


def test_label_comparison_better() -> None:
    assert label_comparison("A", "B") < 0


def test_label_comparison_worse() -> None:
    assert label_comparison("C", "B") > 0


def test_label_comparison_equal() -> None:
    assert label_comparison("B", "B") == 0


@pytest.mark.parametrize(
    "a,b,expected_sign",
    [
        ("A++", "G", -1),
        ("G", "A++", 1),
        ("A", "A", 0),
        ("B", "C", -1),
    ],
)
def test_label_comparison_sign(a: str, b: str, expected_sign: int) -> None:
    result = label_comparison(a, b)
    if expected_sign < 0:
        assert result < 0
    elif expected_sign > 0:
        assert result > 0
    else:
        assert result == 0


# ---------------------------------------------------------------------------
# EnergyLabel
# ---------------------------------------------------------------------------


def test_energy_label_is_efficient_a() -> None:
    label = EnergyLabel(label="A", eui=60.0, area_m2=100.0, annual_kwh=6000.0)
    assert label.is_efficient is True


def test_energy_label_is_not_efficient_c() -> None:
    label = EnergyLabel(label="C", eui=120.0, area_m2=100.0, annual_kwh=12000.0)
    assert label.is_efficient is False


def test_energy_label_to_dict_keys() -> None:
    label = EnergyLabel(label="B", eui=90.0, area_m2=200.0, annual_kwh=18000.0)
    d = label.to_dict()
    assert set(d.keys()) == {"label", "eui", "area_m2", "annual_kwh", "rank", "is_efficient"}


# ---------------------------------------------------------------------------
# get_energy_label
# ---------------------------------------------------------------------------


def test_get_energy_label_returns_energy_label() -> None:
    result = get_energy_label(5000.0, 100.0)
    assert isinstance(result, EnergyLabel)


def test_get_energy_label_correct_classification() -> None:
    result = get_energy_label(7500.0, 100.0)
    assert result.label == "B"


def test_get_energy_label_eui_matches() -> None:
    result = get_energy_label(10000.0, 100.0)
    assert result.eui == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_energy_label_to_dict_has_expected_keys() -> None:
    label = get_energy_label(5000.0, 100.0)
    d = label.to_dict()
    assert set(d) == {"label", "eui", "area_m2", "annual_kwh", "rank", "is_efficient"}


def test_energy_label_rank_a_plus_is_positive() -> None:
    label = get_energy_label(2500.0, 100.0)
    assert label.label == "A+"
    assert label.rank >= 0


def test_energy_label_is_efficient_a_plus() -> None:
    label = get_energy_label(2500.0, 100.0)
    assert label.is_efficient is True


def test_energy_label_is_efficient_g() -> None:
    label = get_energy_label(100000.0, 100.0)
    assert label.is_efficient is False


def test_classify_eui_returns_string() -> None:
    result = classify_eui(50.0)
    assert isinstance(result, str)


def test_label_comparison_returns_int() -> None:
    result = label_comparison("A+", "C")
    assert isinstance(result, int)
    assert result < 0
