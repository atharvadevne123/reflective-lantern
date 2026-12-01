"""Energy efficiency label calculation for buildings and appliances.

Implements EU-style energy label classification (A++ through G) based
on energy use intensity (EUI) and reference benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "EnergyClass",
    "EnergyLabel",
    "classify_eui",
    "compute_eui",
    "label_comparison",
]

# EUI thresholds in kWh/m²/year (ascending, A++ → G)
_EUI_THRESHOLDS: list[tuple[str, float]] = [
    ("A++", 25.0),
    ("A+", 50.0),
    ("A", 75.0),
    ("B", 100.0),
    ("C", 150.0),
    ("D", 200.0),
    ("E", 250.0),
    ("F", 300.0),
    ("G", float("inf")),
]

_CLASS_ORDER = [label for label, _ in _EUI_THRESHOLDS]


@dataclass
class EnergyClass:
    """An energy efficiency classification band with a label and maximum EUI threshold."""

    label: str
    max_eui: float

    @property
    def rank(self) -> int:
        """Return the ordinal rank of this class (0 = best); -1 if unknown."""
        return _CLASS_ORDER.index(self.label) if self.label in _CLASS_ORDER else -1


@dataclass
class EnergyLabel:
    """Classification result for a building or appliance."""

    label: str
    eui: float
    area_m2: float
    annual_kwh: float

    @property
    def rank(self) -> int:
        """Return the ordinal rank of this label (0 = best); -1 if unknown."""
        return _CLASS_ORDER.index(self.label) if self.label in _CLASS_ORDER else -1

    @property
    def is_efficient(self) -> bool:
        """Return True if the label ranks B or better."""
        return self.rank <= _CLASS_ORDER.index("B")

    def to_dict(self) -> dict[str, Any]:
        """Serialise the energy label to a JSON-compatible dict."""
        return {
            "label": self.label,
            "eui": round(self.eui, 2),
            "area_m2": self.area_m2,
            "annual_kwh": round(self.annual_kwh, 2),
            "rank": self.rank,
            "is_efficient": self.is_efficient,
        }


def compute_eui(annual_kwh: float, floor_area_m2: float) -> float:
    """Compute Energy Use Intensity.

    Args:
        annual_kwh: Total annual energy consumption in kWh.
        floor_area_m2: Gross floor area in square metres.

    Returns:
        EUI in kWh/m²/year.

    Raises:
        ValueError: If floor_area_m2 is not positive.
    """
    if floor_area_m2 <= 0:
        raise ValueError("floor_area_m2 must be positive")
    return annual_kwh / floor_area_m2


def classify_eui(eui: float) -> str:
    """Classify an EUI value into an energy label (A++ through G).

    Args:
        eui: Energy use intensity in kWh/m²/year.

    Returns:
        Label string such as ``'A'``, ``'B'``, ``'C'``, etc.
    """
    for label, threshold in _EUI_THRESHOLDS:
        if eui < threshold:
            return label
    return "G"


def label_comparison(label_a: str, label_b: str) -> int:
    """Compare two energy labels.

    Returns:
        Negative if *label_a* is better, 0 if equal, positive if worse.
    """
    rank_a = _CLASS_ORDER.index(label_a) if label_a in _CLASS_ORDER else len(_CLASS_ORDER)
    rank_b = _CLASS_ORDER.index(label_b) if label_b in _CLASS_ORDER else len(_CLASS_ORDER)
    return rank_a - rank_b


def get_energy_label(annual_kwh: float, floor_area_m2: float) -> EnergyLabel:
    """Create an :class:`EnergyLabel` for a building.

    Args:
        annual_kwh: Total annual energy consumption.
        floor_area_m2: Gross floor area.

    Returns:
        :class:`EnergyLabel` with classification and metrics.
    """
    eui = compute_eui(annual_kwh, floor_area_m2)
    label = classify_eui(eui)
    return EnergyLabel(
        label=label,
        eui=eui,
        area_m2=floor_area_m2,
        annual_kwh=annual_kwh,
    )
