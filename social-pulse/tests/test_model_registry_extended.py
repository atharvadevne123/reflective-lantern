"""Extended tests for model_registry helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from app.model_registry import (
    REGISTRY_PATH,
    delete_model,
    get_latest_promoted,
    get_model_by_id,
    list_models,
    model_count,
    promote_model,
    promoted_count,
    register_model,
)


@pytest.fixture(autouse=True)
def _clean_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = tmp_path / "registry.json"
    monkeypatch.setattr("app.model_registry.REGISTRY_PATH", reg)


def test_register_returns_entry() -> None:
    entry = register_model("run-1", "1.0.0", 0.85, 0.80, 100)
    assert entry["run_id"] == "run-1"
    assert entry["model_version"] == "1.0.0"
    assert entry["promoted"] is False


def test_model_count_empty() -> None:
    assert model_count() == 0


def test_model_count_after_register() -> None:
    register_model("run-a", "1.0.0", 0.9, 0.85, 50)
    register_model("run-b", "1.0.1", 0.91, 0.86, 60)
    assert model_count() == 2


def test_promoted_count_none_promoted() -> None:
    register_model("run-1", "1.0.0", 0.8, 0.75, 100)
    assert promoted_count() == 0


def test_promoted_count_after_promote() -> None:
    register_model("run-1", "1.0.0", 0.8, 0.75, 100)
    register_model("run-2", "1.1.0", 0.9, 0.85, 200)
    promote_model("run-1")
    assert promoted_count() == 1


def test_list_models_newest_first() -> None:
    register_model("r1", "1.0", 0.8, 0.7, 10)
    register_model("r2", "1.1", 0.9, 0.8, 20)
    models = list_models()
    assert models[0]["run_id"] == "r2"
    assert models[1]["run_id"] == "r1"


def test_get_model_by_id_found() -> None:
    register_model("run-x", "2.0.0", 0.95, 0.90, 300)
    entry = get_model_by_id("run-x")
    assert entry is not None
    assert entry["model_version"] == "2.0.0"


def test_get_model_by_id_missing_returns_none() -> None:
    assert get_model_by_id("nonexistent") is None


def test_delete_model_success() -> None:
    register_model("del-me", "1.0.0", 0.8, 0.7, 10)
    assert delete_model("del-me") is True
    assert get_model_by_id("del-me") is None


def test_delete_model_missing_returns_false() -> None:
    assert delete_model("ghost") is False


def test_get_latest_promoted_none() -> None:
    register_model("run-1", "1.0.0", 0.8, 0.7, 10)
    assert get_latest_promoted() is None


def test_get_latest_promoted_returns_entry() -> None:
    register_model("run-1", "1.0.0", 0.8, 0.7, 10)
    promote_model("run-1")
    promoted = get_latest_promoted()
    assert promoted is not None
    assert promoted["run_id"] == "run-1"
