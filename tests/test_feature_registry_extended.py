"""Extended tests for app.feature_registry – registration, lookup, deprecation."""

from __future__ import annotations

import pytest

from app.feature_registry import FeatureDefinition, FeatureRegistry


def _make_def(name: str = "kwh", dtype: str = "float") -> FeatureDefinition:
    return FeatureDefinition(name=name, description="test feature", dtype=dtype)


class TestFeatureRegistryRegister:
    def test_register_and_get(self) -> None:
        reg = FeatureRegistry()
        fd = _make_def("kwh")
        reg.register(fd)
        assert reg.get("kwh") is fd

    def test_get_unknown_returns_none(self) -> None:
        reg = FeatureRegistry()
        assert reg.get("nonexistent") is None

    def test_require_raises_for_unknown(self) -> None:
        reg = FeatureRegistry()
        with pytest.raises((KeyError, ValueError)):
            reg.require("missing")

    def test_feature_count_increases(self) -> None:
        reg = FeatureRegistry()
        for i in range(5):
            reg.register(_make_def(f"feat_{i}"))
        assert reg.feature_count() == 5

    def test_all_returns_all_features(self) -> None:
        reg = FeatureRegistry()
        reg.register(_make_def("a"))
        reg.register(_make_def("b"))
        all_feats = reg.all()
        names = [f.name for f in all_feats]
        assert "a" in names
        assert "b" in names


class TestFeatureRegistryFilter:
    def test_by_dtype_filters(self) -> None:
        reg = FeatureRegistry()
        reg.register(_make_def("f1", dtype="float"))
        reg.register(_make_def("f2", dtype="int"))
        floats = reg.by_dtype("float")
        assert all(f.dtype == "float" for f in floats)

    def test_by_tag_filters(self) -> None:
        reg = FeatureRegistry()
        fd = FeatureDefinition(name="tagged", tags=["energy", "hourly"])
        reg.register(fd)
        tagged = reg.by_tag("energy")
        assert any(f.name == "tagged" for f in tagged)

    def test_active_excludes_deprecated(self) -> None:
        reg = FeatureRegistry()
        reg.register(_make_def("active_feat"))
        dep = _make_def("dep_feat")
        dep.deprecated = True
        reg.register(dep)
        active = reg.active()
        active_names = [f.name for f in active]
        assert "active_feat" in active_names
        assert "dep_feat" not in active_names


class TestFeatureRegistryDeprecate:
    def test_deprecate_sets_flag(self) -> None:
        reg = FeatureRegistry()
        reg.register(_make_def("old_feat"))
        reg.deprecate("old_feat")
        fd = reg.get("old_feat")
        assert fd is not None
        assert fd.deprecated is True

    @pytest.mark.parametrize("dtype", ["float", "int", "bool", "str"])
    def test_various_dtypes(self, dtype: str) -> None:
        reg = FeatureRegistry()
        reg.register(_make_def(f"feat_{dtype}", dtype=dtype))
        fd = reg.get(f"feat_{dtype}")
        assert fd is not None
        assert fd.dtype == dtype
