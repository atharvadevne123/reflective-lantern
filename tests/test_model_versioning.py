"""Tests for the model_versioning module."""

from __future__ import annotations

import pytest

from app.model_versioning import ModelStage, ModelVersion, ModelVersionRegistry

# ---------------------------------------------------------------------------
# ModelVersion
# ---------------------------------------------------------------------------


def test_model_version_default_stage() -> None:
    mv = ModelVersion(model_name="energy_forecast", version="1.0.0")
    assert mv.stage == ModelStage.STAGING


def test_model_version_promote_changes_stage() -> None:
    mv = ModelVersion(model_name="m", version="1")
    mv.promote(ModelStage.PRODUCTION)
    assert mv.stage == ModelStage.PRODUCTION


def test_model_version_to_dict_keys() -> None:
    mv = ModelVersion(model_name="m", version="1", metrics={"rmse": 0.1})
    d = mv.to_dict()
    assert set(d.keys()) == {
        "model_name",
        "version",
        "stage",
        "description",
        "metrics",
        "tags",
        "artifact_uri",
    }


def test_model_version_to_dict_values() -> None:
    mv = ModelVersion(model_name="m", version="2.0", metrics={"mae": 5.5}, tags={"env": "prod"})
    d = mv.to_dict()
    assert d["metrics"]["mae"] == pytest.approx(5.5)
    assert d["tags"]["env"] == "prod"


# ---------------------------------------------------------------------------
# ModelVersionRegistry
# ---------------------------------------------------------------------------


@pytest.fixture()
def registry() -> ModelVersionRegistry:
    return ModelVersionRegistry()


def test_registry_register_returns_model_version(registry) -> None:
    mv = registry.register("forecast", "1.0.0")
    assert isinstance(mv, ModelVersion)
    assert mv.version == "1.0.0"


def test_registry_get_returns_version(registry) -> None:
    registry.register("forecast", "1.0.0")
    mv = registry.get("forecast", "1.0.0")
    assert mv is not None
    assert mv.version == "1.0.0"


def test_registry_get_unknown_returns_none(registry) -> None:
    assert registry.get("missing", "1.0.0") is None


def test_registry_get_wrong_version_returns_none(registry) -> None:
    registry.register("forecast", "1.0.0")
    assert registry.get("forecast", "9.9.9") is None


def test_registry_latest_returns_last(registry) -> None:
    registry.register("forecast", "1.0.0")
    registry.register("forecast", "2.0.0")
    assert registry.latest("forecast").version == "2.0.0"


def test_registry_latest_no_model_returns_none(registry) -> None:
    assert registry.latest("missing") is None


def test_registry_production_returns_production_version(registry) -> None:
    registry.register("forecast", "1.0.0")
    registry.register("forecast", "2.0.0")
    registry.promote("forecast", "2.0.0", ModelStage.PRODUCTION)
    prod = registry.production("forecast")
    assert prod is not None
    assert prod.version == "2.0.0"


def test_registry_production_no_production_returns_none(registry) -> None:
    registry.register("forecast", "1.0.0")
    assert registry.production("forecast") is None


def test_registry_promote_changes_stage(registry) -> None:
    registry.register("forecast", "1.0.0")
    registry.promote("forecast", "1.0.0", ModelStage.PRODUCTION)
    assert registry.get("forecast", "1.0.0").stage == ModelStage.PRODUCTION


def test_registry_promote_unknown_raises(registry) -> None:
    with pytest.raises(KeyError):
        registry.promote("missing", "1.0.0", ModelStage.PRODUCTION)


def test_registry_all_versions(registry) -> None:
    registry.register("forecast", "1.0.0")
    registry.register("forecast", "2.0.0")
    assert len(registry.all_versions("forecast")) == 2


def test_registry_by_stage(registry) -> None:
    registry.register("forecast", "1.0.0")
    registry.register("forecast", "2.0.0")
    registry.promote("forecast", "2.0.0", ModelStage.PRODUCTION)
    prod_versions = registry.by_stage("forecast", ModelStage.PRODUCTION)
    staging_versions = registry.by_stage("forecast", ModelStage.STAGING)
    assert len(prod_versions) == 1
    assert len(staging_versions) == 1


def test_registry_model_names_sorted(registry) -> None:
    registry.register("zebra_model", "1.0")
    registry.register("alpha_model", "1.0")
    names = registry.model_names()
    assert names == sorted(names)


def test_registry_to_dict_structure(registry) -> None:
    registry.register("forecast", "1.0.0", metrics={"rmse": 0.5})
    d = registry.to_dict()
    assert "forecast" in d
    assert len(d["forecast"]) == 1


def test_registry_multiple_models(registry) -> None:
    registry.register("forecast", "1.0.0")
    registry.register("anomaly", "1.0.0")
    assert set(registry.model_names()) == {"forecast", "anomaly"}


@pytest.mark.parametrize(
    "stage,expected_value",
    [
        (ModelStage.STAGING, "staging"),
        (ModelStage.PRODUCTION, "production"),
        (ModelStage.ARCHIVED, "archived"),
    ],
)
def test_model_stage_values(stage: ModelStage, expected_value: str) -> None:
    assert stage.value == expected_value


@pytest.mark.parametrize(
    "versions",
    [
        ["1.0.0", "1.1.0", "2.0.0"],
        ["0.1.0"],
        ["1.0.0", "1.0.1"],
    ],
)
def test_registry_all_versions_count(versions: list[str]) -> None:
    reg = ModelVersionRegistry()
    for v in versions:
        reg.register("m", v)
    assert len(reg.all_versions("m")) == len(versions)


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_model_version_to_dict_has_stage() -> None:
    mv = ModelVersion(model_name="m", version="1.0.0")
    d = mv.to_dict()
    assert "stage" in d
    assert "version" in d


def test_model_version_promote_to_production() -> None:
    mv = ModelVersion(model_name="m", version="1.0.0")
    assert mv.stage == ModelStage.STAGING
    mv.promote(ModelStage.PRODUCTION)
    assert mv.stage == ModelStage.PRODUCTION


def test_registry_latest_version_is_last_registered() -> None:
    reg = ModelVersionRegistry()
    reg.register("m", "1.0.0")
    reg.register("m", "2.0.0")
    latest = reg.latest("m")
    assert latest is not None
    assert latest.version == "2.0.0"


def test_registry_all_versions_empty_for_unknown() -> None:
    reg = ModelVersionRegistry()
    assert reg.all_versions("unknown") == []
