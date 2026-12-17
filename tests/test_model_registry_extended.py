"""Extended tests for model_registry module."""

from __future__ import annotations

import pytest

from app.model_registry import (
    ModelRegistry,
    ModelStage,
    ModelVersion,
)


def _make_version(name: str = "mymodel", version: str = "1.0.0") -> ModelVersion:
    return ModelVersion(name=name, version=version, artifact_path="/tmp/model.pkl")


def test_model_stage_values() -> None:
    assert ModelStage.STAGING.value == "staging"
    assert ModelStage.PRODUCTION.value == "production"
    assert ModelStage.ARCHIVED.value == "archived"


def test_model_version_defaults() -> None:
    mv = _make_version()
    assert mv.stage == ModelStage.STAGING
    assert mv.metrics == {}
    assert mv.tags == {}


def test_registry_register_basic() -> None:
    reg = ModelRegistry()
    reg.register(_make_version("model_a", "1.0.0"))
    latest = reg.get_latest("model_a")
    assert latest is not None
    assert latest.version == "1.0.0"


def test_registry_register_duplicate_raises() -> None:
    reg = ModelRegistry()
    reg.register(_make_version("model_a", "1.0.0"))
    with pytest.raises(ValueError):
        reg.register(_make_version("model_a", "1.0.0"))


def test_registry_get_latest_multiple_versions() -> None:
    reg = ModelRegistry()
    reg.register(_make_version("m", "1.0.0"))
    reg.register(_make_version("m", "2.0.0"))
    latest = reg.get_latest("m")
    assert latest is not None
    assert latest.version == "2.0.0"


def test_registry_get_latest_missing() -> None:
    reg = ModelRegistry()
    assert reg.get_latest("nonexistent") is None


def test_registry_transition_to_production() -> None:
    reg = ModelRegistry()
    reg.register(_make_version("m", "1.0.0"))
    result = reg.transition_stage("m", "1.0.0", ModelStage.PRODUCTION)
    assert result is True
    prod = reg.get_production("m")
    assert prod is not None
    assert prod.version == "1.0.0"


def test_registry_transition_nonexistent_returns_false() -> None:
    reg = ModelRegistry()
    result = reg.transition_stage("missing", "0.0.0", ModelStage.PRODUCTION)
    assert result is False


def test_registry_get_production_no_production() -> None:
    reg = ModelRegistry()
    reg.register(_make_version("m", "1.0.0"))
    assert reg.get_production("m") is None


def test_registry_get_production_latest_production() -> None:
    reg = ModelRegistry()
    reg.register(_make_version("m", "1.0.0"))
    reg.register(_make_version("m", "2.0.0"))
    reg.transition_stage("m", "1.0.0", ModelStage.PRODUCTION)
    reg.transition_stage("m", "2.0.0", ModelStage.PRODUCTION)
    prod = reg.get_production("m")
    assert prod is not None
    assert prod.version == "2.0.0"


def test_registry_multiple_models() -> None:
    reg = ModelRegistry()
    reg.register(ModelVersion(name="a", version="1.0"))
    reg.register(ModelVersion(name="b", version="1.0"))
    assert reg.get_latest("a") is not None
    assert reg.get_latest("b") is not None
    assert reg.get_latest("c") is None
