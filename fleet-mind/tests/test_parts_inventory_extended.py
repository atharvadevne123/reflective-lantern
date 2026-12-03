"""Extended tests for fleet-mind app/parts_inventory.py."""

from __future__ import annotations

import pytest

from app.parts_inventory import Inventory, Part, reorder_suggestions


def _part(
    part_id: str = "P001",
    name: str = "Filter",
    unit_cost: float = 10.0,
    quantity: int = 50,
    reorder_point: int = 10,
    reorder_quantity: int = 100,
) -> Part:
    return Part(
        part_id=part_id,
        name=name,
        unit_cost=unit_cost,
        quantity_on_hand=quantity,
        reorder_point=reorder_point,
        reorder_quantity=reorder_quantity,
    )


class TestPartExtended:
    def test_part_id_stored(self) -> None:
        p = _part(part_id="X99")
        assert p.part_id == "X99"

    def test_name_stored(self) -> None:
        p = _part(name="Oil Filter")
        assert p.name == "Oil Filter"

    def test_unit_cost_stored(self) -> None:
        p = _part(unit_cost=25.0)
        assert p.unit_cost == pytest.approx(25.0)


class TestInventoryExtended:
    def test_add_and_get_part(self) -> None:
        inv = Inventory()
        p = _part()
        inv.add_part(p)
        assert inv.get_part("P001") is p

    def test_get_missing_part_returns_none(self) -> None:
        inv = Inventory()
        assert inv.get_part("MISSING") is None

    def test_consume_reduces_quantity(self) -> None:
        inv = Inventory()
        inv.add_part(_part(quantity=20))
        inv.consume("P001", 5)
        assert inv.get_part("P001").quantity_on_hand == 15

    def test_consume_insufficient_returns_false(self) -> None:
        inv = Inventory()
        inv.add_part(_part(quantity=5))
        result = inv.consume("P001", 10)
        assert result is False

    def test_consume_missing_part_returns_false(self) -> None:
        inv = Inventory()
        result = inv.consume("MISSING", 1)
        assert result is False

    def test_consume_exact_quantity_succeeds(self) -> None:
        inv = Inventory()
        inv.add_part(_part(quantity=10))
        result = inv.consume("P001", 10)
        assert result is True
        assert inv.get_part("P001").quantity_on_hand == 0

    def test_restock_adds_quantity(self) -> None:
        inv = Inventory()
        inv.add_part(_part(quantity=10))
        inv.restock("P001", 20)
        assert inv.get_part("P001").quantity_on_hand == 30

    def test_restock_missing_part_no_error(self) -> None:
        inv = Inventory()
        inv.restock("MISSING", 10)

    def test_below_reorder_point_empty_on_well_stocked(self) -> None:
        inv = Inventory()
        inv.add_part(_part(quantity=50, reorder_point=10))
        assert inv.below_reorder_point() == []

    def test_below_reorder_point_returns_part(self) -> None:
        inv = Inventory()
        inv.add_part(_part(quantity=5, reorder_point=10))
        result = inv.below_reorder_point()
        assert len(result) == 1

    def test_below_reorder_point_exact_trigger(self) -> None:
        inv = Inventory()
        inv.add_part(_part(quantity=10, reorder_point=10))
        result = inv.below_reorder_point()
        assert len(result) == 1

    def test_total_value_correct(self) -> None:
        inv = Inventory()
        inv.add_part(_part(part_id="A", unit_cost=5.0, quantity=10))
        inv.add_part(_part(part_id="B", unit_cost=2.0, quantity=20))
        assert inv.total_value() == pytest.approx(90.0)

    def test_total_value_empty_inventory(self) -> None:
        inv = Inventory()
        assert inv.total_value() == pytest.approx(0.0)


class TestReorderSuggestionsExtended:
    def test_empty_inventory_no_suggestions(self) -> None:
        inv = Inventory()
        assert reorder_suggestions(inv) == []

    def test_well_stocked_no_suggestions(self) -> None:
        inv = Inventory()
        inv.add_part(_part(quantity=100, reorder_point=10))
        assert reorder_suggestions(inv) == []

    def test_low_stock_generates_suggestion(self) -> None:
        inv = Inventory()
        inv.add_part(_part(quantity=5, reorder_point=10, reorder_quantity=50))
        suggestions = reorder_suggestions(inv)
        assert len(suggestions) == 1

    def test_suggestion_has_expected_keys(self) -> None:
        inv = Inventory()
        inv.add_part(_part(quantity=5, reorder_point=10))
        suggestions = reorder_suggestions(inv)
        for key in ("part_id", "name", "current_qty", "reorder_qty", "estimated_cost"):
            assert key in suggestions[0]

    def test_estimated_cost_correct(self) -> None:
        inv = Inventory()
        inv.add_part(_part(unit_cost=10.0, quantity=5, reorder_point=10, reorder_quantity=50))
        suggestions = reorder_suggestions(inv)
        assert suggestions[0]["estimated_cost"] == pytest.approx(500.0)

    def test_current_qty_in_suggestion(self) -> None:
        inv = Inventory()
        inv.add_part(_part(quantity=3, reorder_point=10))
        suggestions = reorder_suggestions(inv)
        assert suggestions[0]["current_qty"] == 3
