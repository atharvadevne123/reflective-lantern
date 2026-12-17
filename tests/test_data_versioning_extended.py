"""Extended tests for app.data_versioning – lineage, snapshots, and edge cases."""

from __future__ import annotations

import pytest

from app.data_versioning import DataLineage, DataSnapshot


def _make_snap(name: str = "ds", version: str = "1.0", rows: int = 100) -> DataSnapshot:
    return DataSnapshot(
        name=name,
        version=version,
        source="s3://bucket/data",
        schema={"ts": "datetime", "kwh": "float"},
        row_count=rows,
        checksum="abc123",
    )


class TestDataSnapshotImmutability:
    def test_snapshot_stores_name(self) -> None:
        snap = _make_snap("my_ds", "2.0")
        assert snap.name == "my_ds"

    def test_snapshot_stores_version(self) -> None:
        snap = _make_snap(version="3.1.0")
        assert snap.version == "3.1.0"

    def test_snapshot_row_count(self) -> None:
        snap = _make_snap(rows=500)
        assert snap.row_count == 500


class TestDataLineageRecord:
    def test_record_and_get_latest(self) -> None:
        lin = DataLineage()
        snap = _make_snap("ds", "1.0")
        lin.record(snap)
        result = lin.get("ds")
        assert result is snap

    def test_record_multiple_versions(self) -> None:
        lin = DataLineage()
        lin.record(_make_snap("ds", "1.0"))
        lin.record(_make_snap("ds", "2.0"))
        assert lin.get("ds", "1.0") is not None
        assert lin.get("ds", "2.0") is not None

    def test_duplicate_version_raises(self) -> None:
        lin = DataLineage()
        lin.record(_make_snap("ds", "1.0"))
        with pytest.raises(ValueError):
            lin.record(_make_snap("ds", "1.0"))

    def test_get_missing_dataset_returns_none(self) -> None:
        lin = DataLineage()
        assert lin.get("nonexistent") is None

    def test_get_missing_version_returns_none(self) -> None:
        lin = DataLineage()
        lin.record(_make_snap("ds", "1.0"))
        assert lin.get("ds", "9.9") is None

    @pytest.mark.parametrize("n", [1, 3, 5])
    def test_get_latest_returns_last_recorded(self, n: int) -> None:
        lin = DataLineage()
        for i in range(n):
            lin.record(_make_snap("ds", f"{i}.0"))
        result = lin.get("ds")
        assert result is not None
        assert result.version == f"{n - 1}.0"


class TestDataLineageAncestry:
    def test_lineage_empty_for_no_parents(self) -> None:
        lin = DataLineage()
        lin.record(_make_snap("ds", "1.0"))
        ancestors = lin.lineage("ds", "1.0")
        assert ancestors == []

    def test_lineage_with_parent(self) -> None:
        lin = DataLineage()
        parent = DataSnapshot(
            name="ds",
            version="1.0",
            source="s3://bucket/raw",
            schema={},
            row_count=100,
            checksum="p1",
        )
        child = DataSnapshot(
            name="ds",
            version="2.0",
            source="s3://bucket/proc",
            schema={},
            row_count=100,
            checksum="c1",
            parent_versions=["1.0"],
        )
        lin.record(parent)
        lin.record(child)
        ancestors = lin.lineage("ds", "2.0")
        assert parent in ancestors
