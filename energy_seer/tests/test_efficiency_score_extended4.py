"""Tests for improvement_potential() in energy_seer efficiency_score module."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.efficiency_score import improvement_potential


class TestImprovementPotential:
    def test_already_at_grade_a(self) -> None:
        assert improvement_potential(90.0, target_grade="A") == 0.0

    def test_needs_improvement_for_a(self) -> None:
        assert improvement_potential(70.0, target_grade="A") == pytest.approx(10.0)

    def test_already_at_grade_b(self) -> None:
        assert improvement_potential(65.0, target_grade="B") == 0.0

    def test_needs_improvement_for_b(self) -> None:
        assert improvement_potential(50.0, target_grade="B") == pytest.approx(10.0)

    def test_invalid_grade_raises(self) -> None:
        with pytest.raises(KeyError):
            improvement_potential(50.0, target_grade="Z")
