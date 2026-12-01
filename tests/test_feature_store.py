"""Tests for app.feature_store module."""

from __future__ import annotations

import pytest

from app.feature_store import FeatureSet, FeatureStore


def _fs(name="energy", version="1.0.0", features=None) -> FeatureSet:
    return FeatureSet(
        name=name, version=version, features=features if features is not None else {"a": 1}
    )


class TestFeatureSet:
    def test_get_returns_value(self) -> None:
        fs = _fs(features={"x": 42})
        assert fs.get("x") == 42

    def test_get_returns_default(self) -> None:
        fs = _fs(features={})
        assert fs.get("missing", "default") == "default"

    def test_keys_returns_all_names(self) -> None:
        fs = _fs(features={"a": 1, "b": 2})
        assert set(fs.keys()) == {"a", "b"}


class TestFeatureStore:
    def test_publish_and_get_latest(self) -> None:
        store = FeatureStore()
        store.publish(_fs())
        result = store.get_latest("energy")
        assert result is not None
        assert result.version == "1.0.0"

    def test_latest_returns_most_recent(self) -> None:
        store = FeatureStore()
        store.publish(_fs(version="1.0.0"))
        store.publish(_fs(version="2.0.0"))
        assert store.get_latest("energy").version == "2.0.0"

    def test_duplicate_version_raises(self) -> None:
        store = FeatureStore()
        store.publish(_fs(version="1.0.0"))
        with pytest.raises(ValueError, match="already exists"):
            store.publish(_fs(version="1.0.0"))

    def test_get_version_specific(self) -> None:
        store = FeatureStore()
        store.publish(_fs(version="1.0.0"))
        store.publish(_fs(version="2.0.0"))
        result = store.get_version("energy", "1.0.0")
        assert result.version == "1.0.0"

    def test_get_version_not_found_returns_none(self) -> None:
        store = FeatureStore()
        assert store.get_version("energy", "9.9.9") is None

    def test_get_latest_unknown_returns_none(self) -> None:
        store = FeatureStore()
        assert store.get_latest("unknown") is None

    def test_list_versions(self) -> None:
        store = FeatureStore()
        store.publish(_fs(version="1.0.0"))
        store.publish(_fs(version="1.1.0"))
        assert store.list_versions("energy") == ["1.0.0", "1.1.0"]

    def test_list_names(self) -> None:
        store = FeatureStore()
        store.publish(_fs(name="a"))
        store.publish(_fs(name="b"))
        assert set(store.list_names()) == {"a", "b"}

    def test_delete_all_versions(self) -> None:
        store = FeatureStore()
        store.publish(_fs())
        assert store.delete("energy") is True
        assert store.get_latest("energy") is None

    def test_delete_specific_version(self) -> None:
        store = FeatureStore()
        store.publish(_fs(version="1.0.0"))
        store.publish(_fs(version="2.0.0"))
        store.delete("energy", "1.0.0")
        assert store.list_versions("energy") == ["2.0.0"]

    def test_delete_nonexistent_returns_false(self) -> None:
        store = FeatureStore()
        assert store.delete("ghost") is False

    @pytest.mark.parametrize("version", ["1.0.0", "2.0.0", "3.0.0"])
    def test_multiple_versions_retrievable(self, version) -> None:
        store = FeatureStore()
        for v in ["1.0.0", "2.0.0", "3.0.0"]:
            store.publish(_fs(version=v, features={"v": v}))
        result = store.get_version("energy", version)
        assert result.features["v"] == version

    def test_empty_store_list_names_empty(self) -> None:
        store = FeatureStore()
        assert store.list_names() == []

    def test_empty_store_list_versions_empty(self) -> None:
        store = FeatureStore()
        assert store.list_versions("energy") == []

    def test_feature_values_preserved_exactly(self) -> None:
        features = {"a": 1.5, "b": "text", "c": [1, 2, 3], "d": True}
        store = FeatureStore()
        store.publish(_fs(features=features))
        result = store.get_latest("energy")
        assert result.get("a") == 1.5
        assert result.get("b") == "text"
        assert result.get("d") is True

    def test_delete_specific_version_leaves_others(self) -> None:
        store = FeatureStore()
        for v in ["1.0.0", "2.0.0", "3.0.0"]:
            store.publish(_fs(version=v))
        store.delete("energy", "2.0.0")
        remaining = store.list_versions("energy")
        assert "2.0.0" not in remaining
        assert len(remaining) == 2

    def test_publish_multiple_feature_sets_same_version_different_name(self) -> None:
        store = FeatureStore()
        store.publish(_fs(name="setA", version="1.0.0"))
        store.publish(_fs(name="setB", version="1.0.0"))
        assert store.get_latest("setA") is not None
        assert store.get_latest("setB") is not None


@pytest.mark.parametrize("n_versions", [1, 3, 5])
def test_list_versions_count_matches_published(n_versions: int) -> None:
    """list_versions returns one entry per published version."""
    from app.feature_store import FeatureSet, FeatureStore

    store = FeatureStore()
    for i in range(n_versions):
        store.publish(FeatureSet(name="ds", version=f"{i}.0.0", features={"f": [1.0]}))
    assert len(store.list_versions("ds")) == n_versions


@pytest.mark.parametrize("n_names", [1, 3, 5])
def test_list_datasets_includes_all_published_names(n_names: int) -> None:
    """Every distinct name published appears in list_datasets."""
    from app.feature_store import FeatureSet, FeatureStore

    store = FeatureStore()
    names = [f"dataset_{i}" for i in range(n_names)]
    for name in names:
        store.publish(FeatureSet(name=name, version="1.0.0", features={"x": [0.0]}))
    listed = store.list_datasets()
    assert all(name in listed for name in names)


class TestFeatureSetEdgeCases:
    def test_feature_names_preserved(self) -> None:
        from app.feature_store import FeatureSet

        fs = FeatureSet(name="my_ds", version="1.0.0", features={"a": [1.0], "b": [2.0]})
        assert set(fs.features.keys()) == {"a", "b"}

    @pytest.mark.parametrize("version", ["1.0.0", "2.3.4", "0.0.1"])
    def test_version_string_preserved(self, version: str) -> None:
        from app.feature_store import FeatureSet

        fs = FeatureSet(name="v_test", version=version, features={})
        assert fs.version == version


class TestFeatureStoreVersionCount:
    def test_zero_for_unknown_name(self) -> None:
        store = FeatureStore()
        assert store.version_count("unknown") == 0

    def test_counts_published_versions(self) -> None:
        store = FeatureStore()
        store.publish(_fs(version="1.0.0"))
        store.publish(_fs(version="2.0.0"))
        assert store.version_count("energy") == 2

    @pytest.mark.parametrize("n", [1, 3, 5])
    def test_count_matches_publishes(self, n: int) -> None:
        store = FeatureStore()
        for i in range(n):
            store.publish(_fs(version=f"{i}.0.0"))
        assert store.version_count("energy") == n


class TestFeatureStoreLen:
    def test_empty_store_len_zero(self) -> None:
        store = FeatureStore()
        assert len(store) == 0

    def test_len_counts_all_feature_sets(self) -> None:
        store = FeatureStore()
        store.publish(_fs(name="a", version="1.0.0"))
        store.publish(_fs(name="b", version="1.0.0"))
        assert len(store) == 2

    def test_len_after_delete_decreases(self) -> None:
        store = FeatureStore()
        store.publish(_fs(version="1.0.0"))
        store.publish(_fs(version="2.0.0"))
        store.delete("energy", "1.0.0")
        assert len(store) == 1


class TestFeatureStoreTotalVersions:
    def test_zero_when_empty(self) -> None:
        store = FeatureStore()
        assert store.total_versions() == 0

    def test_counts_across_all_names(self) -> None:
        store = FeatureStore()
        store.publish(_fs(name="a", version="1.0.0"))
        store.publish(_fs(name="a", version="2.0.0"))
        store.publish(_fs(name="b", version="1.0.0"))
        assert store.total_versions() == 3

    @pytest.mark.parametrize("n", [1, 4, 6])
    def test_total_matches_published(self, n: int) -> None:
        store = FeatureStore()
        for i in range(n):
            store.publish(_fs(name=f"ds{i}", version="1.0.0"))
        assert store.total_versions() == n


class TestFeatureStoreAdditionalEdgeCases:
    def test_publish_returns_none_or_featureset(self) -> None:
        store = FeatureStore()
        result = store.publish(_fs())
        # Should not raise; return value may be None or the FeatureSet
        assert result is None or hasattr(result, "version")

    def test_get_version_for_missing_name_returns_none(self) -> None:
        store = FeatureStore()
        assert store.get_version("no_such_name", "1.0.0") is None

    def test_list_names_after_delete_all_reflects_removal(self) -> None:
        store = FeatureStore()
        store.publish(_fs(name="temp", version="1.0.0"))
        store.delete("temp")
        assert "temp" not in store.list_names()

    def test_feature_set_keys_empty_when_no_features(self) -> None:
        fs = _fs(features={})
        assert list(fs.keys()) == []

    def test_get_missing_key_returns_none_default(self) -> None:
        fs = _fs(features={"a": 1})
        assert fs.get("missing") is None
