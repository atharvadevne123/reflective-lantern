"""Tests for is_critical_breach() in ticket-oracle sla_config."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.sla_config import is_critical_breach


class TestIsCriticalBreach:
    def test_p1_breached_is_critical(self) -> None:
        assert is_critical_breach("P1", "Standard", ticket_age_minutes=200)

    def test_p2_breached_gold_is_critical(self) -> None:
        assert is_critical_breach("P2", "Gold", ticket_age_minutes=200)

    def test_p3_breached_not_critical(self) -> None:
        assert not is_critical_breach("P3", "Standard", ticket_age_minutes=2000)

    def test_p1_not_yet_breached_not_critical(self) -> None:
        assert not is_critical_breach("P1", "Standard", ticket_age_minutes=0)

    def test_custom_critical_priorities(self) -> None:
        assert is_critical_breach(
            "P3", "Standard", ticket_age_minutes=2000, critical_priorities=("P3",)
        )
