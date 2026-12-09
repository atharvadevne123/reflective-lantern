"""Model registry tests for Eco-Track."""

from __future__ import annotations

import pytest

from app.model_registry import ModelRegistry


@pytest.fixture()
def registry(tmp_path):
    return ModelRegistry(registry_path=tmp_path / "registry.json")


def test_register_creates_entry(registry):
    entry = registry.register("1.0.0", "/tmp/model.joblib", metrics={"r2": 0.85})
    assert entry.version == "1.0.0"
    assert entry.metrics["r2"] == pytest.approx(0.85)
    assert entry.is_active is False


def test_promote_sets_active(registry):
    registry.register("1.0.0", "/tmp/model.joblib")
    registry.promote("1.0.0")
    assert registry.get_active().version == "1.0.0"


def test_promote_demotes_previous(registry):
    registry.register("1.0.0", "/tmp/model_a.joblib")
    registry.register("1.1.0", "/tmp/model_b.joblib")
    registry.promote("1.0.0")
    registry.promote("1.1.0")
    assert registry.get_active().version == "1.1.0"
    for entry in registry.list_versions():
        if entry.version == "1.0.0":
            assert entry.is_active is False


def test_get_active_none_when_empty(registry):
    assert registry.get_active() is None


def test_promote_unknown_version_raises(registry):
    with pytest.raises(KeyError):
        registry.promote("99.0.0")


def test_list_versions_sorted_newest_first(registry):
    registry.register("1.0.0", "/tmp/a.joblib")
    registry.register("1.1.0", "/tmp/b.joblib")
    versions = registry.list_versions()
    assert versions[0].version == "1.1.0"


def test_registry_persists_across_instances(tmp_path):
    r1 = ModelRegistry(registry_path=tmp_path / "reg.json")
    r1.register("1.0.0", "/tmp/m.joblib")
    r2 = ModelRegistry(registry_path=tmp_path / "reg.json")
    assert len(r2.list_versions()) == 1
