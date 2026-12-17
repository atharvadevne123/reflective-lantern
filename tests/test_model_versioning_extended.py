"""Extended tests for model_versioning module."""

from __future__ import annotations

from app.model_versioning import (
    ModelStage,
    ModelVersion,
    ModelVersionRegistry,
)


def test_model_stage_values() -> None:
    assert ModelStage.STAGING == "staging"
    assert ModelStage.PRODUCTION == "production"
    assert ModelStage.ARCHIVED == "archived"


def test_model_version_defaults() -> None:
    mv = ModelVersion(model_name="mymodel", version="1.0.0")
    assert mv.stage == ModelStage.STAGING
    assert mv.metrics == {}
    assert mv.tags == {}
    assert mv.artifact_uri == ""


def test_model_version_promote() -> None:
    mv = ModelVersion(model_name="m", version="1.0")
    mv.promote(ModelStage.PRODUCTION)
    assert mv.stage == ModelStage.PRODUCTION


def test_model_version_to_dict() -> None:
    mv = ModelVersion(model_name="m", version="1.0", metrics={"mae": 0.1})
    d = mv.to_dict()
    assert d["model_name"] == "m"
    assert d["version"] == "1.0"
    assert d["stage"] == "staging"
    assert d["metrics"]["mae"] == 0.1


def test_registry_register_basic() -> None:
    reg = ModelVersionRegistry()
    mv = reg.register("model_a", "1.0.0")
    assert mv.model_name == "model_a"
    assert mv.version == "1.0.0"


def test_registry_get_specific_version() -> None:
    reg = ModelVersionRegistry()
    reg.register("m", "1.0.0")
    reg.register("m", "2.0.0")
    found = reg.get("m", "1.0.0")
    assert found is not None
    assert found.version == "1.0.0"


def test_registry_get_missing_returns_none() -> None:
    reg = ModelVersionRegistry()
    assert reg.get("missing", "0.0.0") is None


def test_registry_latest_basic() -> None:
    reg = ModelVersionRegistry()
    reg.register("m", "1.0.0")
    reg.register("m", "2.0.0")
    latest = reg.latest("m")
    assert latest is not None
    assert latest.version == "2.0.0"


def test_registry_latest_missing() -> None:
    reg = ModelVersionRegistry()
    assert reg.latest("nonexistent") is None


def test_registry_register_with_metrics() -> None:
    reg = ModelVersionRegistry()
    mv = reg.register("m", "1.0", metrics={"r2": 0.95, "mae": 0.05})
    assert mv.metrics["r2"] == 0.95


def test_registry_register_with_tags() -> None:
    reg = ModelVersionRegistry()
    mv = reg.register("m", "1.0", tags={"env": "prod"})
    assert mv.tags["env"] == "prod"


def test_registry_multiple_models_independent() -> None:
    reg = ModelVersionRegistry()
    reg.register("alpha", "1.0")
    reg.register("beta", "1.0")
    reg.register("alpha", "2.0")
    assert reg.latest("alpha") is not None
    assert reg.latest("alpha").version == "2.0"
    assert reg.latest("beta").version == "1.0"


def test_model_version_archive() -> None:
    reg = ModelVersionRegistry()
    mv = reg.register("m", "1.0")
    mv.promote(ModelStage.ARCHIVED)
    assert mv.stage == ModelStage.ARCHIVED
