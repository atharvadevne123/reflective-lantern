"""Tests for the pipeline_monitor module."""

from __future__ import annotations

import pytest

from app.pipeline_monitor import (
    PipelineMonitor,
    PipelineRun,
    StageResult,
    StageStatus,
    get_global_monitor,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_run(
    pipeline: str = "etl",
    run_id: str = "run-1",
    stages: list[tuple[str, StageStatus, float]] | None = None,
    successful: bool = True,
) -> PipelineRun:
    run = PipelineRun(pipeline_name=pipeline, run_id=run_id)
    if stages is None:
        status = StageStatus.SUCCESS if successful else StageStatus.FAILED
        stages = [("extract", StageStatus.SUCCESS, 10.0), ("load", status, 5.0)]
    for name, status, dur in stages:
        run.add_stage(StageResult(stage_name=name, status=status, duration_ms=dur))
    run.finish()
    return run


# ---------------------------------------------------------------------------
# StageResult
# ---------------------------------------------------------------------------


def test_stage_result_to_dict_keys() -> None:
    sr = StageResult(stage_name="extract", status=StageStatus.SUCCESS, duration_ms=12.5)
    d = sr.to_dict()
    assert set(d.keys()) == {"stage_name", "status", "duration_ms", "error", "metadata"}


def test_stage_result_to_dict_values() -> None:
    sr = StageResult(
        stage_name="transform", status=StageStatus.FAILED, duration_ms=3.0, error="oops"
    )
    d = sr.to_dict()
    assert d["stage_name"] == "transform"
    assert d["status"] == "failed"
    assert d["error"] == "oops"


def test_stage_result_metadata_stored() -> None:
    sr = StageResult(stage_name="load", status=StageStatus.SUCCESS, metadata={"rows": 100})
    assert sr.metadata["rows"] == 100


# ---------------------------------------------------------------------------
# PipelineRun
# ---------------------------------------------------------------------------


def test_pipeline_run_total_duration() -> None:
    run = make_run(stages=[("a", StageStatus.SUCCESS, 10.0), ("b", StageStatus.SUCCESS, 20.0)])
    assert run.total_duration_ms == pytest.approx(30.0)


def test_pipeline_run_success_count() -> None:
    run = make_run(
        stages=[
            ("a", StageStatus.SUCCESS, 1.0),
            ("b", StageStatus.FAILED, 1.0),
            ("c", StageStatus.SUCCESS, 1.0),
        ]
    )
    assert run.success_count == 2


def test_pipeline_run_failure_count() -> None:
    run = make_run(
        stages=[
            ("a", StageStatus.FAILED, 1.0),
            ("b", StageStatus.FAILED, 1.0),
        ]
    )
    assert run.failure_count == 2


def test_pipeline_run_is_successful_all_success() -> None:
    run = make_run(stages=[("a", StageStatus.SUCCESS, 1.0)])
    assert run.is_successful is True


def test_pipeline_run_is_not_successful_with_failure() -> None:
    run = make_run(stages=[("a", StageStatus.SUCCESS, 1.0), ("b", StageStatus.FAILED, 1.0)])
    assert run.is_successful is False


def test_pipeline_run_empty_not_successful() -> None:
    run = PipelineRun(pipeline_name="empty", run_id="r0")
    assert run.is_successful is False


def test_pipeline_run_to_dict_keys() -> None:
    run = make_run()
    d = run.to_dict()
    assert "pipeline_name" in d
    assert "run_id" in d
    assert "stages" in d
    assert "is_successful" in d


def test_pipeline_run_add_stage_increments() -> None:
    run = PipelineRun(pipeline_name="p", run_id="r")
    run.add_stage(StageResult("s1", StageStatus.SUCCESS))
    run.add_stage(StageResult("s2", StageStatus.SUCCESS))
    assert len(run.stages) == 2


# ---------------------------------------------------------------------------
# PipelineMonitor
# ---------------------------------------------------------------------------


@pytest.fixture()
def monitor() -> PipelineMonitor:
    return PipelineMonitor()


def test_monitor_runs_for_empty(monitor) -> None:
    assert monitor.runs_for("etl") == []


def test_monitor_record_run(monitor) -> None:
    monitor.record_run(make_run("etl"))
    assert len(monitor.runs_for("etl")) == 1


def test_monitor_latest_run_returns_last(monitor) -> None:
    monitor.record_run(make_run("etl", run_id="r1"))
    monitor.record_run(make_run("etl", run_id="r2"))
    assert monitor.latest_run("etl").run_id == "r2"


def test_monitor_latest_run_unknown_pipeline(monitor) -> None:
    assert monitor.latest_run("missing") is None


def test_monitor_success_rate_all_pass(monitor) -> None:
    for i in range(4):
        monitor.record_run(make_run("etl", run_id=f"r{i}"))
    assert monitor.success_rate("etl") == pytest.approx(1.0)


def test_monitor_success_rate_mixed(monitor) -> None:
    monitor.record_run(make_run("etl", stages=[("a", StageStatus.SUCCESS, 1.0)]))
    monitor.record_run(make_run("etl", stages=[("a", StageStatus.FAILED, 1.0)]))
    assert monitor.success_rate("etl") == pytest.approx(0.5)


def test_monitor_success_rate_no_runs(monitor) -> None:
    assert monitor.success_rate("unknown") == 0.0


def test_monitor_slowest_stage(monitor) -> None:
    monitor.record_run(
        make_run(
            "etl",
            stages=[
                ("fast", StageStatus.SUCCESS, 5.0),
                ("slow", StageStatus.SUCCESS, 50.0),
            ],
        )
    )
    assert monitor.slowest_stage("etl") == "slow"


def test_monitor_slowest_stage_no_runs(monitor) -> None:
    assert monitor.slowest_stage("missing") is None


def test_monitor_reset_clears_all(monitor) -> None:
    monitor.record_run(make_run("etl"))
    monitor.reset()
    assert monitor.runs_for("etl") == []


def test_monitor_summary_structure(monitor) -> None:
    monitor.record_run(make_run("etl"))
    s = monitor.summary()
    assert "total_runs" in s
    assert "pipelines" in s
    assert "etl" in s["pipelines"]


def test_monitor_summary_counts(monitor) -> None:
    monitor.record_run(make_run("etl"))
    monitor.record_run(make_run("etl"))
    assert monitor.summary()["total_runs"] == 2
    assert monitor.summary()["pipelines"]["etl"]["run_count"] == 2


def test_monitor_multiple_pipelines(monitor) -> None:
    monitor.record_run(make_run("etl"))
    monitor.record_run(make_run("serving"))
    s = monitor.summary()
    assert "etl" in s["pipelines"]
    assert "serving" in s["pipelines"]


# ---------------------------------------------------------------------------
# Global monitor
# ---------------------------------------------------------------------------


def test_get_global_monitor_returns_same_instance() -> None:
    m1 = get_global_monitor()
    m2 = get_global_monitor()
    assert m1 is m2


# ---------------------------------------------------------------------------
# StageStatus enum
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status,expected",
    [
        (StageStatus.PENDING, "pending"),
        (StageStatus.RUNNING, "running"),
        (StageStatus.SUCCESS, "success"),
        (StageStatus.FAILED, "failed"),
        (StageStatus.SKIPPED, "skipped"),
    ],
)
def test_stage_status_values(status: StageStatus, expected: str) -> None:
    assert status.value == expected


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_stage_result_to_dict_exact_keys() -> None:
    result = StageResult("ingest", StageStatus.SUCCESS, duration_ms=12.5)
    d = result.to_dict()
    assert set(d) == {"stage_name", "status", "duration_ms", "error", "metadata"}


def test_pipeline_run_total_duration_two_stages() -> None:
    run = PipelineRun("pipe", "r1")
    run.add_stage(StageResult("a", StageStatus.SUCCESS, duration_ms=10.0))
    run.add_stage(StageResult("b", StageStatus.SUCCESS, duration_ms=20.0))
    assert run.total_duration_ms == pytest.approx(30.0)


def test_pipeline_run_mixed_statuses() -> None:
    run = PipelineRun("pipe", "r1")
    run.add_stage(StageResult("a", StageStatus.SUCCESS))
    run.add_stage(StageResult("b", StageStatus.FAILED))
    assert run.success_count == 1
    assert run.failure_count == 1


def test_pipeline_run_is_successful_no_failures() -> None:
    run = PipelineRun("pipe", "r1")
    run.add_stage(StageResult("a", StageStatus.SUCCESS))
    assert run.is_successful is True


def test_pipeline_run_is_successful_empty() -> None:
    run = PipelineRun("pipe", "r1")
    assert run.is_successful is False


def test_pipeline_run_to_dict_contains_stages() -> None:
    run = PipelineRun("pipe", "r1")
    run.add_stage(StageResult("a", StageStatus.SUCCESS))
    d = run.to_dict()
    assert "stages" in d
    assert len(d["stages"]) == 1
