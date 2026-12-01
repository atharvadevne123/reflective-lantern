"""Tests for the grid_topology module."""

from __future__ import annotations

import pytest

from app.grid_topology import (
    BusNode,
    GridLine,
    GridTopology,
    compute_line_loss,
    compute_voltage_drop,
)

# ---------------------------------------------------------------------------
# BusNode
# ---------------------------------------------------------------------------


def test_bus_node_net_injection_generation_only() -> None:
    node = BusNode("A", voltage_kv=11.0, generation_kw=100.0, load_kw=0.0)
    assert node.net_injection_kw == pytest.approx(100.0)


def test_bus_node_net_injection_load_only() -> None:
    node = BusNode("A", voltage_kv=11.0, load_kw=50.0)
    assert node.net_injection_kw == pytest.approx(-50.0)


def test_bus_node_net_injection_balanced() -> None:
    node = BusNode("A", voltage_kv=33.0, load_kw=100.0, generation_kw=100.0)
    assert node.net_injection_kw == pytest.approx(0.0)


def test_bus_node_to_dict_keys() -> None:
    node = BusNode("A", voltage_kv=11.0)
    d = node.to_dict()
    assert set(d.keys()) == {
        "node_id",
        "voltage_kv",
        "load_kw",
        "generation_kw",
        "net_injection_kw",
        "is_reference",
    }


def test_bus_node_reference_flag() -> None:
    node = BusNode("slack", voltage_kv=33.0, is_reference=True)
    assert node.is_reference is True


# ---------------------------------------------------------------------------
# GridLine
# ---------------------------------------------------------------------------


def test_grid_line_resistance_per_km() -> None:
    line = GridLine("L1", "A", "B", resistance_ohm=2.0, length_km=2.0)
    assert line.resistance_per_km == pytest.approx(1.0)


def test_grid_line_is_overloaded_true() -> None:
    line = GridLine("L1", "A", "B", resistance_ohm=0.5, max_capacity_kw=100.0)
    assert line.is_overloaded(150.0) is True


def test_grid_line_is_overloaded_false() -> None:
    line = GridLine("L1", "A", "B", resistance_ohm=0.5, max_capacity_kw=100.0)
    assert line.is_overloaded(50.0) is False


def test_grid_line_to_dict_keys() -> None:
    line = GridLine("L1", "A", "B", resistance_ohm=0.5)
    d = line.to_dict()
    assert "line_id" in d
    assert "from_node" in d
    assert "to_node" in d


# ---------------------------------------------------------------------------
# GridTopology
# ---------------------------------------------------------------------------


@pytest.fixture()
def topology() -> GridTopology:
    t = GridTopology()
    t.add_node(BusNode("A", 11.0, load_kw=50.0))
    t.add_node(BusNode("B", 11.0, generation_kw=100.0))
    t.add_line(GridLine("L1", "A", "B", resistance_ohm=0.5))
    return t


def test_topology_node_count(topology) -> None:
    assert topology.node_count == 2


def test_topology_line_count(topology) -> None:
    assert topology.line_count == 1


def test_topology_total_load(topology) -> None:
    assert topology.total_load_kw == pytest.approx(50.0)


def test_topology_total_generation(topology) -> None:
    assert topology.total_generation_kw == pytest.approx(100.0)


def test_topology_get_node(topology) -> None:
    assert topology.get_node("A") is not None
    assert topology.get_node("missing") is None


def test_topology_get_line(topology) -> None:
    assert topology.get_line("L1") is not None
    assert topology.get_line("L99") is None


def test_topology_neighbors(topology) -> None:
    neighbors = topology.neighbors("A")
    assert "B" in neighbors


def test_topology_neighbors_no_connections() -> None:
    t = GridTopology()
    t.add_node(BusNode("isolated", 11.0))
    assert t.neighbors("isolated") == []


def test_topology_to_dict_keys(topology) -> None:
    d = topology.to_dict()
    assert set(d.keys()) == {"node_count", "line_count", "total_load_kw", "total_generation_kw"}


# ---------------------------------------------------------------------------
# compute_line_loss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "current_a,resistance_ohm,expected_w",
    [
        (10.0, 1.0, 100.0),
        (0.0, 5.0, 0.0),
        (5.0, 2.0, 50.0),
    ],
)
def test_compute_line_loss_parametrized(
    current_a: float, resistance_ohm: float, expected_w: float
) -> None:
    assert compute_line_loss(current_a, resistance_ohm) == pytest.approx(expected_w)


def test_compute_line_loss_negative_resistance_raises() -> None:
    with pytest.raises(ValueError):
        compute_line_loss(10.0, -1.0)


# ---------------------------------------------------------------------------
# compute_voltage_drop
# ---------------------------------------------------------------------------


def test_compute_voltage_drop_unity_pf() -> None:
    result = compute_voltage_drop(100.0, resistance_ohm=0.5, reactance_ohm=0.0, power_factor=1.0)
    assert result == pytest.approx(50.0)


def test_compute_voltage_drop_zero_current() -> None:
    result = compute_voltage_drop(0.0, resistance_ohm=1.0, reactance_ohm=1.0)
    assert result == pytest.approx(0.0)


def test_compute_voltage_drop_pf_clamped() -> None:
    result_over = compute_voltage_drop(10.0, 1.0, power_factor=1.5)
    result_unity = compute_voltage_drop(10.0, 1.0, power_factor=1.0)
    assert result_over == pytest.approx(result_unity)


@pytest.mark.parametrize("pf", [0.8, 0.9, 1.0])
def test_compute_voltage_drop_positive(pf: float) -> None:
    result = compute_voltage_drop(50.0, 0.5, 0.3, power_factor=pf)
    assert result >= 0.0


# ---------------------------------------------------------------------------
# GridTopology extra coverage
# ---------------------------------------------------------------------------


def test_grid_topology_get_node_missing() -> None:
    topo = GridTopology()
    assert topo.get_node("x") is None


def test_grid_topology_get_line_missing() -> None:
    topo = GridTopology()
    assert topo.get_line("x") is None


def test_grid_topology_neighbors_isolated_node() -> None:
    topo = GridTopology()
    topo.add_node(BusNode("n1", 11.0))
    assert topo.neighbors("n1") == []


def test_grid_topology_neighbors_connected() -> None:
    topo = GridTopology()
    topo.add_node(BusNode("n1", 11.0))
    topo.add_node(BusNode("n2", 11.0))
    topo.add_line(GridLine("l1", "n1", "n2", 0.5))
    assert "n2" in topo.neighbors("n1")
    assert "n1" in topo.neighbors("n2")


def test_grid_topology_to_dict_keys() -> None:
    topo = GridTopology()
    d = topo.to_dict()
    assert set(d) == {"node_count", "line_count", "total_load_kw", "total_generation_kw"}


def test_bus_node_to_dict_contains_net_injection() -> None:
    node = BusNode("n1", 11.0, load_kw=100.0, generation_kw=150.0)
    d = node.to_dict()
    assert d["net_injection_kw"] == pytest.approx(50.0)
