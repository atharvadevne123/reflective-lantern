"""Extended tests for forge-guard health check utilities."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from app.health import check_database_reachable, check_model_loaded, composite_health


class TestCheckModelLoadedExtended:
    """Extended tests for model file health check."""

    def test_missing_model_not_ok(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nonexistent.joblib"))
        result = check_model_loaded()
        assert result["model_file_exists"] is False
        assert result["ok"] is False
        assert result["model_file_size_bytes"] == 0

    def test_empty_model_file_not_ok(self, tmp_path, monkeypatch):
        empty = tmp_path / "empty_model.joblib"
        empty.write_bytes(b"")
        monkeypatch.setenv("MODEL_PATH", str(empty))
        result = check_model_loaded()
        assert result["model_file_exists"] is True
        assert result["model_file_size_bytes"] == 0
        assert result["ok"] is False

    def test_valid_model_file_ok(self, tmp_path, monkeypatch):
        model_file = tmp_path / "model.joblib"
        model_file.write_bytes(b"fake_model_data")
        monkeypatch.setenv("MODEL_PATH", str(model_file))
        result = check_model_loaded()
        assert result["model_file_exists"] is True
        assert result["model_file_size_bytes"] > 0
        assert result["ok"] is True

    def test_result_has_required_keys(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.joblib"))
        result = check_model_loaded()
        assert "model_file_exists" in result
        assert "model_file_size_bytes" in result
        assert "ok" in result

    def test_default_path_used_when_no_env(self, monkeypatch):
        monkeypatch.delenv("MODEL_PATH", raising=False)
        result = check_model_loaded()
        assert isinstance(result["ok"], bool)

    def test_large_model_file_reports_size(self, tmp_path, monkeypatch):
        model_file = tmp_path / "large_model.joblib"
        model_file.write_bytes(b"x" * 10000)
        monkeypatch.setenv("MODEL_PATH", str(model_file))
        result = check_model_loaded()
        assert result["model_file_size_bytes"] == 10000
        assert result["ok"] is True


class TestCheckDatabaseReachableExtended:
    """Extended tests for database connectivity probe."""

    def test_sqlite_in_memory_reachable(self):
        result = check_database_reachable("sqlite:///:memory:")
        assert result["reachable"] is True
        assert result.get("error") is None

    def test_url_scheme_in_result(self):
        result = check_database_reachable("sqlite:///:memory:")
        assert result["url_scheme"] == "sqlite"

    def test_invalid_url_not_reachable(self):
        result = check_database_reachable("invalid://nonexistent:9999/db")
        assert result["reachable"] is False
        assert "error" in result

    def test_error_message_string(self):
        result = check_database_reachable("invalid://bad:host/db")
        assert isinstance(result.get("error", ""), str)

    def test_no_url_uses_env(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
        result = check_database_reachable()
        assert result["reachable"] is True

    def test_explicit_url_overrides_env(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
        result = check_database_reachable("sqlite:///:memory:")
        assert result["reachable"] is True

    def test_result_has_reachable_key(self):
        result = check_database_reachable("sqlite:///:memory:")
        assert "reachable" in result


class TestCompositeHealthExtended:
    """Extended tests for composite_health aggregation."""

    def test_composite_health_has_status_key(self):
        result = composite_health()
        assert "status" in result

    def test_composite_health_has_model_key(self):
        result = composite_health()
        assert "model" in result

    def test_composite_health_has_database_key(self):
        result = composite_health()
        assert "database" in result

    def test_status_is_string(self):
        result = composite_health()
        assert isinstance(result["status"], str)

    def test_status_is_valid_value(self):
        result = composite_health()
        assert result["status"] in {"healthy", "degraded"}

    def test_degraded_when_model_missing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nonexistent.joblib"))
        monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
        result = composite_health()
        assert result["status"] == "degraded"

    def test_healthy_when_model_exists(self, tmp_path, monkeypatch):
        model_file = tmp_path / "model.joblib"
        model_file.write_bytes(b"model_data")
        monkeypatch.setenv("MODEL_PATH", str(model_file))
        monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
        result = composite_health()
        assert result["status"] == "healthy"

    def test_model_sub_dict_has_ok_key(self):
        result = composite_health()
        assert "ok" in result["model"]

    def test_database_sub_dict_has_reachable_key(self):
        result = composite_health()
        assert "reachable" in result["database"]
