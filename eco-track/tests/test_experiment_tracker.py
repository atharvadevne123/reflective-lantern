"""Experiment tracker tests for Eco-Track."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from app.experiment_tracker import ExperimentRun, ExperimentTracker


@pytest.fixture()
def tmp_tracker(tmp_path):
    return ExperimentTracker(log_path=tmp_path / "runs.jsonl")


def test_start_run_returns_run(tmp_tracker):
    run = tmp_tracker.start_run("xgboost", params={"n_estimators": 100})
    assert run.model_name == "xgboost"
    assert run.params["n_estimators"] == 100
    assert run.end_time is None


def test_end_run_sets_end_time(tmp_tracker):
    run = tmp_tracker.start_run("rf")
    tmp_tracker.end_run(run, {"r2": 0.85, "mae": 200.0})
    assert run.end_time is not None
    assert run.metrics["r2"] == pytest.approx(0.85)


def test_end_run_writes_to_file(tmp_tracker, tmp_path):
    run = tmp_tracker.start_run("xgb")
    tmp_tracker.end_run(run, {"r2": 0.90})
    log_file = tmp_path / "runs.jsonl"
    assert log_file.exists()
    with open(log_file) as f:
        line = f.readline()
    data = json.loads(line)
    assert data["model_name"] == "xgb"
    assert data["metrics"]["r2"] == pytest.approx(0.90)


def test_load_runs_returns_all(tmp_tracker):
    for i in range(3):
        run = tmp_tracker.start_run(f"model_{i}")
        tmp_tracker.end_run(run, {"r2": 0.8 + i * 0.05})
    runs = tmp_tracker.load_runs()
    assert len(runs) == 3


def test_load_runs_empty_when_no_file(tmp_path):
    tracker = ExperimentTracker(log_path=tmp_path / "nonexistent.jsonl")
    assert tracker.load_runs() == []


def test_duration_seconds(tmp_tracker):
    run = tmp_tracker.start_run("test")
    tmp_tracker.end_run(run, {})
    assert run.duration_seconds is not None
    assert run.duration_seconds >= 0
