"""Tests for the feature_registry module."""

from __future__ import annotations

import pytest

from app.feature_registry import (
    FeatureDefinition,
    FeatureRegistry,
    get_global_registry,
)

# ---------------------------------------------------------------------------
# FeatureDefinition
# ---------------------------------------------------------------------------


def test_feature_definition_defaults() -> None:
    fd = FeatureDefinition(name="kwh")
    assert fd.dtype == "float"
    assert fd.version == "1.0.0"
    assert fd.deprecated is False
    assert fd.tags == []


def test_feature_definition_to_dict_keys() -> None:
    fd = FeatureDefinition(name="kwh", description="kilowatt hours")
    d = fd.to_dict()
    assert set(d.keys()) == {
        "name",
        "description",
        "dtype",
        "version",
        "min_value",
        "max_value",
        "tags",
        "deprecated",
    }


def test_feature_definition_to_dict_values() -> None:
    fd = FeatureDefinition(
        name="voltage", dtype="float", min_value=0.0, max_value=400.0, tags=["electrical"]
    )
    d = fd.to_dict()
    assert d["name"] == "voltage"
    assert d["min_value"] == 0.0
    assert d["max_value"] == 400.0
    assert "electrical" in d["tags"]


# ---------------------------------------------------------------------------
# FeatureRegistry
# ---------------------------------------------------------------------------


@pytest.fixture()
def registry() -> FeatureRegistry:
    return FeatureRegistry()


def test_registry_starts_empty(registry) -> None:
    assert registry.feature_count == 0


def test_registry_register_returns_definition(registry) -> None:
    fd = registry.register("kwh", dtype="float")
    assert isinstance(fd, FeatureDefinition)
    assert fd.name == "kwh"


def test_registry_register_duplicate_raises(registry) -> None:
    registry.register("kwh")
    with pytest.raises(ValueError, match="already registered"):
        registry.register("kwh")


def test_registry_get_returns_definition(registry) -> None:
    registry.register("voltage")
    result = registry.get("voltage")
    assert result is not None
    assert result.name == "voltage"


def test_registry_get_unknown_returns_none(registry) -> None:
    assert registry.get("nonexistent") is None


def test_registry_require_returns_definition(registry) -> None:
    registry.register("current")
    fd = registry.require("current")
    assert fd.name == "current"


def test_registry_require_unknown_raises(registry) -> None:
    with pytest.raises(KeyError, match="not registered"):
        registry.require("missing")


def test_registry_update_field(registry) -> None:
    registry.register("kwh", version="1.0.0")
    registry.update("kwh", version="2.0.0")
    assert registry.get("kwh").version == "2.0.0"


def test_registry_update_unknown_raises(registry) -> None:
    with pytest.raises(KeyError):
        registry.update("missing", version="2.0.0")


def test_registry_deprecate_sets_flag(registry) -> None:
    registry.register("old_feature")
    registry.deprecate("old_feature")
    assert registry.get("old_feature").deprecated is True


def test_registry_active_excludes_deprecated(registry) -> None:
    registry.register("active_feat")
    registry.register("old_feat")
    registry.deprecate("old_feat")
    active = registry.active()
    names = [f.name for f in active]
    assert "active_feat" in names
    assert "old_feat" not in names


def test_registry_by_tag_filters_correctly(registry) -> None:
    registry.register("power_kw", tags=["electrical", "primary"])
    registry.register("temp_c", tags=["environmental"])
    result = registry.by_tag("electrical")
    assert len(result) == 1
    assert result[0].name == "power_kw"


def test_registry_by_dtype_filters_correctly(registry) -> None:
    registry.register("kwh", dtype="float")
    registry.register("meter_id", dtype="str")
    floats = registry.by_dtype("float")
    strs = registry.by_dtype("str")
    assert all(f.dtype == "float" for f in floats)
    assert all(f.dtype == "str" for f in strs)


def test_registry_all_sorted_by_name(registry) -> None:
    for name in ["z_feat", "a_feat", "m_feat"]:
        registry.register(name)
    names = [f.name for f in registry.all()]
    assert names == sorted(names)


def test_registry_to_dict_structure(registry) -> None:
    registry.register("f1")
    registry.register("f2")
    registry.deprecate("f2")
    d = registry.to_dict()
    assert d["feature_count"] == 2
    assert d["active_count"] == 1
    assert len(d["features"]) == 2


def test_registry_to_dict_empty(registry) -> None:
    d = registry.to_dict()
    assert d["feature_count"] == 0
    assert d["features"] == []


# ---------------------------------------------------------------------------
# Multiple features
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "names",
    [
        ["kwh", "voltage", "current"],
        ["temp_c", "humidity_pct"],
        ["distance_km"],
    ],
)
def test_registry_register_multiple(names: list) -> None:
    reg = FeatureRegistry()
    for n in names:
        reg.register(n)
    assert reg.feature_count == len(names)


# ---------------------------------------------------------------------------
# Global registry
# ---------------------------------------------------------------------------


def test_get_global_registry_returns_same_instance() -> None:
    r1 = get_global_registry()
    r2 = get_global_registry()
    assert r1 is r2
