"""Grid topology utilities for electrical network analysis.

Models nodes (buses) and edges (lines/transformers) in an electrical
distribution network, with simple power flow and loss calculations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "BusNode",
    "GridLine",
    "GridTopology",
    "compute_line_loss",
    "compute_voltage_drop",
]


@dataclass
class BusNode:
    """A bus node in the electrical grid."""

    node_id: str
    voltage_kv: float
    load_kw: float = 0.0
    generation_kw: float = 0.0
    is_reference: bool = False

    @property
    def net_injection_kw(self) -> float:
        """Net power injection at this bus (generation minus load) in kW."""
        return self.generation_kw - self.load_kw

    def to_dict(self) -> dict[str, Any]:
        """Serialise bus data to a JSON-compatible dict."""
        return {
            "node_id": self.node_id,
            "voltage_kv": self.voltage_kv,
            "load_kw": self.load_kw,
            "generation_kw": self.generation_kw,
            "net_injection_kw": round(self.net_injection_kw, 4),
            "is_reference": self.is_reference,
        }


@dataclass
class GridLine:
    """A transmission or distribution line between two buses."""

    line_id: str
    from_node: str
    to_node: str
    resistance_ohm: float
    length_km: float = 1.0
    max_capacity_kw: float = float("inf")

    @property
    def resistance_per_km(self) -> float:
        """Resistance in Ω per km of line length."""
        return self.resistance_ohm / max(self.length_km, 1e-9)

    def is_overloaded(self, flow_kw: float) -> bool:
        """Return True if the absolute power flow exceeds the rated line capacity."""
        return abs(flow_kw) > self.max_capacity_kw

    def to_dict(self) -> dict[str, Any]:
        """Serialise line data to a JSON-compatible dict."""
        return {
            "line_id": self.line_id,
            "from_node": self.from_node,
            "to_node": self.to_node,
            "resistance_ohm": self.resistance_ohm,
            "length_km": self.length_km,
            "max_capacity_kw": self.max_capacity_kw,
        }


class GridTopology:
    """In-memory representation of a distribution grid topology."""

    def __init__(self) -> None:
        """Initialise an empty grid topology with no nodes or lines."""
        self._nodes: dict[str, BusNode] = {}
        self._lines: dict[str, GridLine] = {}

    def add_node(self, node: BusNode) -> None:
        """Add a bus node to the topology, keyed by its node_id."""
        self._nodes[node.node_id] = node

    def add_line(self, line: GridLine) -> None:
        """Add a grid line to the topology, keyed by its line_id."""
        self._lines[line.line_id] = line

    def get_node(self, node_id: str) -> BusNode | None:
        """Return the node with the given *node_id*, or None if not found."""
        return self._nodes.get(node_id)

    def get_line(self, line_id: str) -> GridLine | None:
        """Return the line with the given *line_id*, or None if not found."""
        return self._lines.get(line_id)

    @property
    def node_count(self) -> int:
        """Total number of bus nodes in the topology."""
        return len(self._nodes)

    @property
    def line_count(self) -> int:
        """Total number of grid lines in the topology."""
        return len(self._lines)

    @property
    def total_load_kw(self) -> float:
        """Sum of load_kw across all bus nodes."""
        return sum(n.load_kw for n in self._nodes.values())

    @property
    def total_generation_kw(self) -> float:
        """Sum of generation_kw across all bus nodes."""
        return sum(n.generation_kw for n in self._nodes.values())

    def neighbors(self, node_id: str) -> list[str]:
        """Return IDs of nodes directly connected to *node_id*."""
        result: list[str] = []
        for line in self._lines.values():
            if line.from_node == node_id:
                result.append(line.to_node)
            elif line.to_node == node_id:
                result.append(line.from_node)
        return result

    def to_dict(self) -> dict[str, Any]:
        """Serialise topology summary to a JSON-compatible dict."""
        return {
            "node_count": self.node_count,
            "line_count": self.line_count,
            "total_load_kw": round(self.total_load_kw, 4),
            "total_generation_kw": round(self.total_generation_kw, 4),
        }


def compute_line_loss(current_a: float, resistance_ohm: float) -> float:
    """Compute resistive power loss on a line using I²R.

    Args:
        current_a: Current in amperes.
        resistance_ohm: Line resistance in ohms.

    Returns:
        Power loss in watts.

    Raises:
        ValueError: If resistance is negative.
    """
    if resistance_ohm < 0:
        raise ValueError("resistance_ohm must be non-negative")
    return current_a**2 * resistance_ohm


def compute_voltage_drop(
    current_a: float,
    resistance_ohm: float,
    reactance_ohm: float = 0.0,
    power_factor: float = 1.0,
) -> float:
    """Estimate voltage drop across a line segment.

    Uses the approximate formula: ΔV ≈ I(R cos θ + X sin θ).

    Args:
        current_a: Line current in amperes.
        resistance_ohm: Resistance in ohms.
        reactance_ohm: Reactance in ohms.
        power_factor: Power factor (0–1).

    Returns:
        Approximate voltage drop in volts.
    """
    import math

    pf = max(0.0, min(1.0, power_factor))
    sin_theta = math.sqrt(max(0.0, 1.0 - pf**2))
    return current_a * (resistance_ohm * pf + reactance_ohm * sin_theta)
