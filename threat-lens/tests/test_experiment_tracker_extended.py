"""Extended tests for threat-lens app/experiment_tracker.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.experiment_tracker import ExperimentTracker


class TestExperimentTrackerExtended:
    def test_default_experiment_name(self) -> None:
        tracker = ExperimentTracker()
        assert tracker.experiment_name == "threat-lens"

    def test_custom_experiment_name(self) -> None:
        tracker = ExperimentTracker(experiment_name="my-exp")
        assert tracker.experiment_name == "my-exp"

    def test_enabled_false_without_tracking_uri(self, monkeypatch) -> None:
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        tracker = ExperimentTracker()
        assert tracker.enabled is False

    def test_log_run_returns_bool(self, tmp_path, monkeypatch) -> None:
        import app.experiment_tracker as et_mod
        log_path = tmp_path / "runs.jsonl"
        monkeypatch.setattr(et_mod, "LOCAL_RUNS_PATH", log_path)
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        tracker = ExperimentTracker()
        result = tracker.log_run(params={"lr": 0.01}, metrics={"acc": 0.9})
        assert isinstance(result, bool)

    def test_log_run_falls_back_to_local(self, tmp_path, monkeypatch) -> None:
        import app.experiment_tracker as et_mod
        log_path = tmp_path / "runs.jsonl"
        monkeypatch.setattr(et_mod, "LOCAL_RUNS_PATH", log_path)
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        tracker = ExperimentTracker()
        tracker.log_run(params={"epochs": 10}, metrics={"loss": 0.5})
        assert log_path.exists()

    def test_log_run_writes_valid_jsonl(self, tmp_path, monkeypatch) -> None:
        import app.experiment_tracker as et_mod
        log_path = tmp_path / "runs.jsonl"
        monkeypatch.setattr(et_mod, "LOCAL_RUNS_PATH", log_path)
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        tracker = ExperimentTracker()
        tracker.log_run(params={"a": 1}, metrics={"b": 2.0})
        content = log_path.read_text().strip()
        record = json.loads(content)
        assert "params" in record
        assert "metrics" in record

    def test_log_run_stores_experiment_name(self, tmp_path, monkeypatch) -> None:
        import app.experiment_tracker as et_mod
        log_path = tmp_path / "runs.jsonl"
        monkeypatch.setattr(et_mod, "LOCAL_RUNS_PATH", log_path)
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        tracker = ExperimentTracker(experiment_name="test-exp")
        tracker.log_run(params={}, metrics={})
        record = json.loads(log_path.read_text().strip())
        assert record["experiment"] == "test-exp"

    def test_log_run_stores_tags(self, tmp_path, monkeypatch) -> None:
        import app.experiment_tracker as et_mod
        log_path = tmp_path / "runs.jsonl"
        monkeypatch.setattr(et_mod, "LOCAL_RUNS_PATH", log_path)
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        tracker = ExperimentTracker()
        tracker.log_run(params={}, metrics={}, tags={"env": "test"})
        record = json.loads(log_path.read_text().strip())
        assert record["tags"] == {"env": "test"}

    def test_log_run_empty_tags_when_none(self, tmp_path, monkeypatch) -> None:
        import app.experiment_tracker as et_mod
        log_path = tmp_path / "runs.jsonl"
        monkeypatch.setattr(et_mod, "LOCAL_RUNS_PATH", log_path)
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        tracker = ExperimentTracker()
        tracker.log_run(params={}, metrics={}, tags=None)
        record = json.loads(log_path.read_text().strip())
        assert record["tags"] == {}

    def test_multiple_runs_appended(self, tmp_path, monkeypatch) -> None:
        import app.experiment_tracker as et_mod
        log_path = tmp_path / "runs.jsonl"
        monkeypatch.setattr(et_mod, "LOCAL_RUNS_PATH", log_path)
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        tracker = ExperimentTracker()
        for i in range(3):
            tracker.log_run(params={"run": i}, metrics={})
        lines = [line for line in log_path.read_text().splitlines() if line.strip()]
        assert len(lines) == 3


class TestReadLocalRunsExtended:
    def test_missing_file_returns_empty(self, tmp_path) -> None:
        result = ExperimentTracker.read_local_runs(tmp_path / "nonexistent.jsonl")
        assert result == []

    def test_reads_written_runs(self, tmp_path, monkeypatch) -> None:
        import app.experiment_tracker as et_mod
        log_path = tmp_path / "runs.jsonl"
        monkeypatch.setattr(et_mod, "LOCAL_RUNS_PATH", log_path)
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        tracker = ExperimentTracker()
        tracker.log_run(params={"x": 1}, metrics={"y": 2.0})
        runs = ExperimentTracker.read_local_runs(log_path)
        assert len(runs) == 1
        assert runs[0]["params"] == {"x": 1}

    def test_skips_malformed_lines(self, tmp_path) -> None:
        log_path = tmp_path / "runs.jsonl"
        log_path.write_text('{"valid": true}\nNOT JSON\n{"also": "valid"}\n')
        runs = ExperimentTracker.read_local_runs(log_path)
        assert len(runs) == 2

    def test_returns_list_of_dicts(self, tmp_path, monkeypatch) -> None:
        log_path = tmp_path / "runs.jsonl"
        monkeypatch.setenv("EXPERIMENT_LOG", str(log_path))
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        tracker = ExperimentTracker()
        tracker.log_run(params={}, metrics={})
        runs = ExperimentTracker.read_local_runs(log_path)
        assert isinstance(runs, list)
        assert all(isinstance(r, dict) for r in runs)
