"""Extended tests for MLflow and S3 stubs in claim-cast."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from app.mlflow_stub import end_run, get_runs, log_metric, log_param, start_run
from app.s3_stub import download_artifact, list_artifacts, upload_artifact


class TestMLflowStubExtended:
    """Extended tests for MLflow stub functions."""

    def test_start_run_default_name(self):
        run = start_run()
        assert run["run_name"] == "train"
        assert "run_id" in run
        assert "start_time" in run

    def test_start_run_custom_name(self):
        run = start_run("evaluation-run")
        assert run["run_name"] == "evaluation-run"

    def test_run_id_format(self):
        run = start_run("id-test")
        assert run["run_id"].startswith("stub_")
        assert len(run["run_id"]) == 9  # "stub_" + 4 digits

    def test_log_multiple_params(self):
        run = start_run("multi-param")
        log_param(run, "lr", 0.01)
        log_param(run, "depth", 5)
        log_param(run, "n_estimators", 200)
        assert run["params"]["lr"] == "0.01"
        assert run["params"]["depth"] == "5"
        assert run["params"]["n_estimators"] == "200"

    def test_log_multiple_metrics(self):
        run = start_run("multi-metric")
        log_metric(run, "accuracy", 0.95)
        log_metric(run, "precision", 0.92)
        log_metric(run, "recall", 0.88)
        assert run["metrics"]["accuracy"] == 0.95
        assert run["metrics"]["precision"] == 0.92
        assert run["metrics"]["recall"] == 0.88

    def test_end_run_sets_end_time(self):
        run = start_run("time-test")
        end_run(run)
        assert "end_time" in run
        assert run["end_time"] is not None

    def test_end_run_writes_jsonl(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        run = start_run("write-test")
        log_metric(run, "f1", 0.80)
        end_run(run)
        log_path = tmp_path / "mlflow_runs.jsonl"
        assert log_path.exists()
        import json
        lines = log_path.read_text().strip().split("\n")
        assert len(lines) >= 1
        data = json.loads(lines[-1])
        assert data["status"] == "FINISHED"

    def test_get_runs_returns_copy(self):
        runs_before = len(get_runs())
        start_run("copy-test")
        runs_after = len(get_runs())
        assert runs_after == runs_before + 1

    def test_multiple_runs_sequential_ids(self):
        run1 = start_run("seq-1")
        run2 = start_run("seq-2")
        id1 = int(run1["run_id"].split("_")[1])
        id2 = int(run2["run_id"].split("_")[1])
        assert id2 > id1

    def test_run_initial_status_running(self):
        run = start_run("status-test")
        assert run["status"] == "RUNNING"
        assert run.get("end_time") is None


class TestS3StubExtended:
    """Extended tests for S3 stub functions."""

    def test_upload_artifact_default_key(self, tmp_path):
        dummy = tmp_path / "model.joblib"
        dummy.write_bytes(b"fake_model")
        uri = upload_artifact(str(dummy))
        assert "model.joblib" in uri
        assert uri.startswith("s3://")

    def test_upload_artifact_custom_key(self, tmp_path):
        dummy = tmp_path / "artifact.bin"
        dummy.write_bytes(b"data")
        uri = upload_artifact(str(dummy), key="custom/path/artifact.bin")
        assert "custom/path/artifact.bin" in uri

    def test_upload_nonexistent_file(self):
        uri = upload_artifact("/nonexistent/path/model.joblib")
        assert uri.startswith("s3://")

    def test_upload_returns_s3_scheme(self, tmp_path):
        f = tmp_path / "test.pkl"
        f.write_bytes(b"pkl_data")
        uri = upload_artifact(str(f))
        assert uri.startswith("s3://claim-cast-artifacts/")

    def test_download_returns_path_object(self):
        result = download_artifact("s3://bucket/key/model.joblib", "/tmp/model.joblib")
        assert isinstance(result, Path)
        assert str(result) == "/tmp/model.joblib"

    def test_download_invalid_uri_raises(self):
        with pytest.raises(ValueError, match="Invalid S3 URI"):
            download_artifact("http://bucket/key", "/tmp/out")

    def test_download_empty_uri_raises(self):
        with pytest.raises(ValueError):
            download_artifact("", "/tmp/out")

    def test_list_artifacts_empty_list(self):
        result = list_artifacts()
        assert isinstance(result, list)
        assert len(result) == 0

    def test_list_artifacts_with_prefix(self):
        result = list_artifacts("models/v2")
        assert isinstance(result, list)

    def test_list_artifacts_none_prefix(self):
        result = list_artifacts(None)
        assert isinstance(result, list)

    def test_upload_path_object(self, tmp_path):
        f = tmp_path / "weights.bin"
        f.write_bytes(b"weights")
        uri = upload_artifact(f)
        assert isinstance(uri, str)
        assert "s3://" in uri

    @pytest.mark.parametrize("bucket_env,prefix_env", [
        ("custom-bucket", "custom-prefix"),
        ("prod-artifacts", "models/prod"),
    ])
    def test_upload_respects_env_vars(self, tmp_path, monkeypatch, bucket_env, prefix_env):
        monkeypatch.setenv("S3_BUCKET", bucket_env)
        monkeypatch.setenv("S3_PREFIX", prefix_env)
        f = tmp_path / "artifact.pkl"
        f.write_bytes(b"data")
        import importlib
        import app.s3_stub as s3_mod
        importlib.reload(s3_mod)
        uri = s3_mod.upload_artifact(str(f))
        assert bucket_env in uri
