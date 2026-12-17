"""Extended tests for grid_topology module."""

from __future__ import annotations

import pytest

from app.grid_topology import (
    BusNode,
    GridLine,
    GridTopology,
    compute_line_loss,
    compute_voltage_drop,
)


def test_bus_node_net_injection() -> None:
    node = BusNode(node_id="n1", voltage_kv=11.0, load_kw=100.0, generation_kw=150.0)
    assert node.net_injection_kw == 50.0


def test_bus_node_net_injection_load_only() -> None:
    node = BusNode(node_id="n2", voltage_kv=11.0, load_kw=200.0)
    assert node.net_injection_kw == -200.0


def test_bus_node_to_dict() -> None:
    node = BusNode(node_id="n3", voltage_kv=33.0, load_kw=50.0, is_reference=True)
    d = node.to_dict()
    assert d["node_id"] == "n3"
    assert d["is_reference"] is True
    assert "net_injection_kw" in d


def test_grid_line_resistance_per_km() -> None:
    line = GridLine(line_id="L1", from_node="a", to_node="b", resistance_ohm=10.0, length_km=5.0)
    assert line.resistance_per_km == 2.0


def test_grid_line_is_overloaded_true() -> None:
    line = GridLine(line_id="L2", from_node="a", to_node="b", resistance_ohm=1.0, max_capacity_kw=100.0)
    assert line.is_overloaded(150.0) is True


def test_grid_line_is_overloaded_false() -> None:
    line = GridLine(line_id="L3", from_node="a", to_node="b", resistance_ohm=1.0, max_capacity_kw=100.0)
    assert line.is_overloaded(99.0) is False


def test_grid_line_to_dict() -> None:
    line = GridLine(line_id="L4", from_node="x", to_node="y", resistance_ohm=2.0, length_km=3.0)
    d = line.to_dict()
    assert d["line_id"] == "L4"
    assert d["from_node"] == "x"
    assert d["to_node"] == "y"


def test_grid_topology_add_and_get_node() -> None:
    topology = GridTopology()
    node = BusNode(node_id="bus1", voltage_kv=11.0, load_kw=50.0)
    topology.add_node(node)
    assert topology.get_node("bus1") is node
    assert topology.node_count == 1


def test_grid_topology_get_missing_node() -> None:
    topology = GridTopology()
    assert topology.get_node("nonexistent") is None


def test_grid_topology_add_line() -> None:
    topology = GridTopology()
    line = GridLine(line_id="line1", from_node="a", to_node="b", resistance_ohm=1.0)
    topology.add_line(line)
    assert topology.line_count == 1
    assert topology.get_line("line1") is line


def test_grid_topology_totals() -> None:
    topology = GridTopology()
    topology.add_node(BusNode(node_id="n1", voltage_kv=11.0, load_kw=100.0, generation_kw=50.0))
    topology.add_node(BusNode(node_id="n2", voltage_kv=11.0, load_kw=200.0, generation_kw=250.0))
    assert topology.total_load_kw == 300.0
    assert topology.total_generation_kw == 300.0


def test_grid_topology_neighbors() -> None:
    topology = GridTopology()
    topology.add_node(BusNode(node_id="a", voltage_kv=11.0))
    topology.add_node(BusNode(node_id="b", voltage_kv=11.0))
    topology.add_node(BusNode(node_id="c", voltage_kv=11.0))
    topology.add_line(GridLine(line_id="L1", from_node="a", to_node="b", resistance_ohm=1.0))
    topology.add_line(GridLine(line_id="L2", from_node="a", to_node="c", resistance_ohm=1.0))
    neighbors = topology.neighbors("a")
    assert set(neighbors) == {"b", "c"}


def test_grid_topology_to_dict() -> None:
    topology = GridTopology()
    d = topology.to_dict()
    assert d["node_count"] == 0
    assert d["line_count"] == 0


def test_compute_line_loss_basic() -> None:
    loss = compute_line_loss(10.0, 2.0)
    assert loss == 200.0


def test_compute_line_loss_zero_resistance() -> None:
    assert compute_line_loss(100.0, 0.0) == 0.0


def test_compute_line_loss_negative_resistance() -> None:
    with pytest.raises(ValueError):
        compute_line_loss(10.0, -1.0)


def test_compute_voltage_drop_unity_pf() -> None:
    drop = compute_voltage_drop(10.0, 5.0, power_factor=1.0)
    assert drop == 50.0


def test_compute_voltage_drop_pf_clamped() -> None:
    drop_low = compute_voltage_drop(10.0, 5.0, power_factor=-0.5)
    drop_high = compute_voltage_drop(10.0, 5.0, power_factor=1.5)
    assert drop_low >= 0.0
    assert drop_high >= 0.0


def test_compute_voltage_drop_with_reactance() -> None:
    import math

    pf = 0.8
    sin_theta = math.sqrt(1 - pf**2)
    expected = 10.0 * (5.0 * pf + 2.0 * sin_theta)
    result = compute_voltage_drop(10.0, 5.0, reactance_ohm=2.0, power_factor=pf)
    assert abs(result - expected) < 0.001
