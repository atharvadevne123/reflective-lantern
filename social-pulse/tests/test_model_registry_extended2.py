"""Extended tests for social-pulse model_registry — promote, demote, get_by_id helpers."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

import app.model_registry as registry_mod
from app.model_registry import (
    get_model_by_id,
    list_models,
    promote_model,
    register_model,
)


@pytest.fixture(autouse=True)
def _isolated_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect registry file to a temp path for each test."""
    monkeypatch.setattr(registry_mod, "REGISTRY_PATH", tmp_path / "registry.json")


class TestRegisterModel:
    """Tests for register_model."""

    def test_creates_registry_file(self) -> None:
        """register_model should create the registry file if absent."""
        entry = register_model("run-1", "1.0.0", auc_roc=0.85, f1=0.80, train_samples=500)
        assert registry_mod.REGISTRY_PATH.exists()

    def test_entry_contains_expected_fields(self) -> None:
        """Registered entry should contain all supplied fields."""
        entry = register_model("run-2", "1.1.0", auc_roc=0.90, f1=0.88, train_samples=1000)
        assert entry["run_id"] == "run-2"
        assert entry["model_version"] == "1.1.0"
        assert entry["auc_roc"] == pytest.approx(0.90)
        assert entry["f1"] == pytest.approx(0.88)
        assert entry["train_samples"] == 1000

    def test_promoted_defaults_to_false(self) -> None:
        """promoted field should default to False."""
        entry = register_model("run-3", "2.0.0", auc_roc=0.92, f1=0.91, train_samples=2000)
        assert entry["promoted"] is False

    def test_multiple_registrations_accumulate(self) -> None:
        """Each call should append a new entry without overwriting existing ones."""
        register_model("r1", "1.0.0", 0.8, 0.75, 100)
        register_model("r2", "1.1.0", 0.85, 0.80, 200)
        entries = list_models()
        assert len(entries) == 2


class TestListModels:
    """Tests for list_models."""

    def test_empty_registry_returns_empty_list(self) -> None:
        """list_models should return [] when registry is absent."""
        assert list_models() == []

    def test_returns_all_registered_entries(self) -> None:
        """list_models should return every entry in the registry."""
        register_model("a", "1.0.0", 0.8, 0.7, 100)
        register_model("b", "2.0.0", 0.9, 0.85, 200)
        assert len(list_models()) == 2


class TestGetModelById:
    """Tests for get_model_by_id."""

    def test_returns_matching_entry(self) -> None:
        """get_model_by_id should return the entry with the given run_id."""
        register_model("target-run", "3.0.0", 0.95, 0.93, 5000)
        entry = get_model_by_id("target-run")
        assert entry is not None
        assert entry["run_id"] == "target-run"

    def test_returns_none_for_unknown_id(self) -> None:
        """get_model_by_id should return None for a run_id that was never registered."""
        result = get_model_by_id("does-not-exist")
        assert result is None


class TestPromoteModel:
    """Tests for promote_model."""

    def test_promote_sets_promoted_flag(self) -> None:
        """promote_model should set promoted=True for the specified run_id."""
        register_model("p1", "1.0.0", 0.8, 0.75, 100)
        promote_model("p1")
        entry = get_model_by_id("p1")
        assert entry is not None
        assert entry["promoted"] is True

    def test_promote_demotes_previous(self) -> None:
        """Promoting a new model should demote all others."""
        register_model("old", "1.0.0", 0.8, 0.75, 100)
        promote_model("old")
        register_model("new", "2.0.0", 0.9, 0.85, 200)
        promote_model("new")
        old_entry = get_model_by_id("old")
        new_entry = get_model_by_id("new")
        assert old_entry is not None
        assert new_entry is not None
        assert new_entry["promoted"] is True
        assert old_entry["promoted"] is False

    def test_promote_nonexistent_returns_false(self) -> None:
        """Promoting an unknown run_id should return False or None gracefully."""
        result = promote_model("ghost-run")
        assert not result
