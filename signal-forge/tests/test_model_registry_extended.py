"""Extended tests for signal-forge app/model_registry.py."""

from __future__ import annotations

import pytest

from app.model_registry import ModelRecord, ModelRegistry


class TestModelRecordExtended:
    def test_version_stored(self) -> None:
        r = ModelRecord(version="1.0.0", path="/models/m.pkl", trained_at="2024-01-01")
        assert r.version == "1.0.0"

    def test_path_stored(self) -> None:
        r = ModelRecord(version="1.0.0", path="/models/m.pkl", trained_at="2024-01-01")
        assert r.path == "/models/m.pkl"

    def test_active_default_false(self) -> None:
        r = ModelRecord(version="1.0.0", path="/models/m.pkl", trained_at="2024-01-01")
        assert r.active is False

    def test_metrics_default_empty(self) -> None:
        r = ModelRecord(version="1.0.0", path="/models/m.pkl", trained_at="2024-01-01")
        assert r.metrics == {}

    def test_to_dict_has_version(self) -> None:
        r = ModelRecord(version="1.0.0", path="/models/m.pkl", trained_at="2024-01-01")
        assert r.to_dict()["version"] == "1.0.0"

    def test_to_dict_has_active(self) -> None:
        r = ModelRecord(version="1.0.0", path="/models/m.pkl", trained_at="2024-01-01", active=True)
        assert r.to_dict()["active"] is True

    def test_to_dict_has_metrics(self) -> None:
        r = ModelRecord(version="1.0.0", path="/p", trained_at="2024-01-01", metrics={"acc": 0.9})
        assert r.to_dict()["metrics"] == {"acc": 0.9}


class TestModelRegistryExtended:
    def test_empty_registry_no_active(self, tmp_path) -> None:
        reg = ModelRegistry(registry_path=tmp_path / "registry.json")
        assert reg.get_active() is None

    def test_register_returns_model_record(self, tmp_path) -> None:
        reg = ModelRegistry(registry_path=tmp_path / "registry.json")
        r = reg.register("1.0.0", "/models/m.pkl")
        assert isinstance(r, ModelRecord)

    def test_register_sets_active(self, tmp_path) -> None:
        reg = ModelRegistry(registry_path=tmp_path / "registry.json")
        reg.register("1.0.0", "/models/m.pkl", set_active=True)
        active = reg.get_active()
        assert active is not None
        assert active.version == "1.0.0"

    def test_register_not_active(self, tmp_path) -> None:
        reg = ModelRegistry(registry_path=tmp_path / "registry.json")
        reg.register("1.0.0", "/models/m.pkl", set_active=False)
        assert reg.get_active() is None

    def test_new_active_deactivates_old(self, tmp_path) -> None:
        reg = ModelRegistry(registry_path=tmp_path / "registry.json")
        reg.register("1.0.0", "/models/m1.pkl", set_active=True)
        reg.register("2.0.0", "/models/m2.pkl", set_active=True)
        active = reg.get_active()
        assert active.version == "2.0.0"

    def test_list_all_returns_newest_first(self, tmp_path) -> None:
        reg = ModelRegistry(registry_path=tmp_path / "registry.json")
        reg.register("1.0.0", "/m1.pkl", set_active=False)
        reg.register("2.0.0", "/m2.pkl", set_active=False)
        records = reg.list_all()
        assert records[0].version == "2.0.0"

    def test_list_all_empty_registry(self, tmp_path) -> None:
        reg = ModelRegistry(registry_path=tmp_path / "registry.json")
        assert reg.list_all() == []

    def test_metrics_stored(self, tmp_path) -> None:
        reg = ModelRegistry(registry_path=tmp_path / "registry.json")
        r = reg.register("1.0.0", "/m.pkl", metrics={"auc": 0.95})
        assert r.metrics["auc"] == pytest.approx(0.95)

    def test_registry_persists_to_file(self, tmp_path) -> None:
        path = tmp_path / "registry.json"
        reg = ModelRegistry(registry_path=path)
        reg.register("1.0.0", "/m.pkl")
        assert path.exists()

    def test_registry_loads_from_file(self, tmp_path) -> None:
        path = tmp_path / "registry.json"
        reg = ModelRegistry(registry_path=path)
        reg.register("1.0.0", "/m.pkl", set_active=True)
        reg2 = ModelRegistry(registry_path=path)
        assert len(reg2.list_all()) == 1

    def test_active_model_survives_reload(self, tmp_path) -> None:
        path = tmp_path / "registry.json"
        reg = ModelRegistry(registry_path=path)
        reg.register("1.0.0", "/m.pkl", set_active=True)
        reg2 = ModelRegistry(registry_path=path)
        active = reg2.get_active()
        assert active is not None
        assert active.version == "1.0.0"

    def test_multiple_registrations_all_listed(self, tmp_path) -> None:
        reg = ModelRegistry(registry_path=tmp_path / "registry.json")
        for i in range(3):
            reg.register(f"1.{i}.0", f"/m{i}.pkl", set_active=False)
        assert len(reg.list_all()) == 3
