"""Extended tests for mlflow_stub module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.mlflow_stub as stub
from app.mlflow_stub import (
    clear_runs,
    get_best_run,
    latest_run,
    list_runs,
    log_metrics,
    log_training_run,
    run_count,
    run_exists,
    set_tracking_uri,
)


@pytest.fixture(autouse=True)
def clean_run_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_log = tmp_path / "mlflow_runs.jsonl"
    monkeypatch.setattr(stub, "_RUN_LOG", run_log)
    monkeypatch.setattr(stub, "_TRACKING_URI", "")


def test_log_metrics_basic() -> None:
    result = log_metrics("run1", {"mae": 0.1, "r2": 0.9})
    assert result == "run1"


def test_log_metrics_creates_file() -> None:
    log_metrics("run1", {"mae": 0.5})
    assert stub._RUN_LOG.exists()
    lines = stub._RUN_LOG.read_text().strip().split("\n")
    data = json.loads(lines[-1])
    assert data["run"] == "run1"
    assert data["metrics"]["mae"] == 0.5


def test_log_training_run_no_uri() -> None:
    result = log_training_run({"lr": 0.01}, {"accuracy": 0.95})
    assert result is None


def test_log_training_run_with_uri() -> None:
    stub._TRACKING_URI = "file:///tmp"
    result = log_training_run({"lr": 0.01}, {"accuracy": 0.95}, run_name="exp1")
    assert result == "exp1"
    stub._TRACKING_URI = ""


def test_clear_runs() -> None:
    log_metrics("r1", {"v": 1.0})
    clear_runs()
    assert run_count() == 0


def test_run_count_basic() -> None:
    log_metrics("r1", {"v": 1.0})
    log_metrics("r2", {"v": 2.0})
    assert run_count() == 2


def test_latest_run() -> None:
    log_metrics("r1", {"v": 1.0})
    log_metrics("r2", {"v": 2.0})
    result = latest_run()
    assert result is not None
    assert result["run"] == "r2"


def test_latest_run_empty() -> None:
    clear_runs()
    assert latest_run() is None


def test_list_runs_basic() -> None:
    log_metrics("r1", {"v": 1.0})
    log_metrics("r2", {"v": 2.0})
    runs = list_runs()
    assert len(runs) == 2


def test_run_exists_true() -> None:
    log_metrics("my_run", {"v": 1.0})
    assert run_exists("my_run") is True


def test_run_exists_false() -> None:
    assert run_exists("nonexistent_xyz") is False


def test_get_best_run() -> None:
    log_metrics("run_a", {"accuracy": 0.7})
    log_metrics("run_b", {"accuracy": 0.9})
    best = get_best_run("accuracy")
    assert best is not None
    assert best["run"] == "run_b"


def test_set_tracking_uri() -> None:
    set_tracking_uri("file:///tmp/mlruns")
    assert stub._TRACKING_URI == "file:///tmp/mlruns"
    set_tracking_uri("")
