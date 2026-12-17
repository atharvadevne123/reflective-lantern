"""Extended tests for app.feature_store – versioning, retrieval, and edge cases."""

from __future__ import annotations

import pytest

from app.feature_store import FeatureSet, FeatureStore


def _make_fset(name: str = "ds", version: str = "1.0", n: int = 3) -> FeatureSet:
    return FeatureSet(
        name=name,
        version=version,
        features={f"feat_{i}": float(i) for i in range(n)},
    )


class TestFeatureStorePublish:
    def test_publish_and_get_latest(self) -> None:
        store = FeatureStore()
        fs = _make_fset("ds", "1.0")
        store.publish(fs)
        result = store.get_latest("ds")
        assert result is fs

    def test_get_specific_version(self) -> None:
        store = FeatureStore()
        store.publish(_make_fset("ds", "1.0"))
        store.publish(_make_fset("ds", "2.0"))
        v1 = store.get_version("ds", "1.0")
        assert v1 is not None
        assert v1.version == "1.0"

    def test_get_unknown_dataset_returns_none(self) -> None:
        store = FeatureStore()
        assert store.get_latest("nonexistent") is None

    def test_list_names_includes_published(self) -> None:
        store = FeatureStore()
        store.publish(_make_fset("alpha"))
        store.publish(_make_fset("beta"))
        names = store.list_names()
        assert "alpha" in names
        assert "beta" in names

    def test_list_versions(self) -> None:
        store = FeatureStore()
        for v in ["1.0", "2.0", "3.0"]:
            store.publish(_make_fset("ds", v))
        versions = store.list_versions("ds")
        assert len(versions) == 3

    def test_version_count(self) -> None:
        store = FeatureStore()
        for v in ["1.0", "2.0"]:
            store.publish(_make_fset("ds", v))
        assert store.version_count("ds") == 2

    def test_total_versions_across_datasets(self) -> None:
        store = FeatureStore()
        store.publish(_make_fset("a", "1.0"))
        store.publish(_make_fset("b", "1.0"))
        store.publish(_make_fset("b", "2.0"))
        assert store.total_versions() == 3


class TestFeatureStoreDelete:
    def test_delete_removes_version(self) -> None:
        store = FeatureStore()
        store.publish(_make_fset("ds", "1.0"))
        store.publish(_make_fset("ds", "2.0"))
        store.delete("ds", "1.0")
        assert store.get_version("ds", "1.0") is None

    def test_delete_unknown_does_not_raise(self) -> None:
        store = FeatureStore()
        store.delete("nonexistent", "1.0")


class TestFeatureSetContents:
    def test_feature_values_stored(self) -> None:
        fs = _make_fset(n=5)
        assert len(fs.features) == 5

    @pytest.mark.parametrize("n_features", [0, 1, 10])
    def test_various_feature_counts(self, n_features: int) -> None:
        fs = _make_fset(n=n_features)
        assert len(fs.features) == n_features
