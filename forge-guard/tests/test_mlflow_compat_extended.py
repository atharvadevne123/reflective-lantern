"""Extended MLflow compatibility tests for Forge-Guard."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest


def test_log_run_returns_string_run_id(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from app.mlflow_compat import log_run
    run_id = log_run({"accuracy": 0.95, "loss": 0.1})
    assert isinstance(run_id, str)
    assert len(run_id) > 0


def test_log_run_creates_manifest_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from app.mlflow_compat import log_run
    run_id = log_run({"f1_macro": 0.88})
    manifest_path = tmp_path / "mlruns" / "0" / run_id / "manifest.json"
    assert manifest_path.exists()


def test_log_run_manifest_contains_metrics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from app.mlflow_compat import log_run
    metrics = {"precision": 0.91, "recall": 0.87}
    run_id = log_run(metrics)
    manifest_path = tmp_path / "mlruns" / "0" / run_id / "manifest.json"
    data = json.loads(manifest_path.read_text())
    assert data["metrics"]["precision"] == pytest.approx(0.91, abs=1e-6)
    assert data["metrics"]["recall"] == pytest.approx(0.87, abs=1e-6)


def test_log_run_manifest_contains_params(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from app.mlflow_compat import log_run
    params = {"n_estimators": 200, "max_depth": 5}
    run_id = log_run({"accuracy": 0.9}, params=params)
    manifest_path = tmp_path / "mlruns" / "0" / run_id / "manifest.json"
    data = json.loads(manifest_path.read_text())
    assert data["params"]["n_estimators"] == 200


def test_log_run_manifest_contains_run_id(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from app.mlflow_compat import log_run
    run_id = log_run({"loss": 0.05})
    manifest_path = tmp_path / "mlruns" / "0" / run_id / "manifest.json"
    data = json.loads(manifest_path.read_text())
    assert data["run_id"] == run_id


def test_log_run_empty_params_defaults_to_empty_dict(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from app.mlflow_compat import log_run
    run_id = log_run({"accuracy": 0.8})
    manifest_path = tmp_path / "mlruns" / "0" / run_id / "manifest.json"
    data = json.loads(manifest_path.read_text())
    assert data["params"] == {}


def test_log_run_multiple_calls_create_separate_dirs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import time
    from app.mlflow_compat import log_run
    run_id_1 = log_run({"accuracy": 0.9})
    time.sleep(0.01)
    run_id_2 = log_run({"accuracy": 0.91})
    assert run_id_1 != run_id_2


def test_log_run_manifest_is_valid_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from app.mlflow_compat import log_run
    run_id = log_run({"rmse": 1.23})
    manifest_path = tmp_path / "mlruns" / "0" / run_id / "manifest.json"
    text = manifest_path.read_text()
    parsed = json.loads(text)
    assert isinstance(parsed, dict)
