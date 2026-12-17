"""Extended tests for pipeline_monitor module."""

from __future__ import annotations

from app.pipeline_monitor import (
    PipelineMonitor,
    PipelineRun,
    StageResult,
    StageStatus,
    get_global_monitor,
)


def test_stage_status_values() -> None:
    assert StageStatus.PENDING == "pending"
    assert StageStatus.RUNNING == "running"
    assert StageStatus.SUCCESS == "success"
    assert StageStatus.FAILED == "failed"
    assert StageStatus.SKIPPED == "skipped"


def test_stage_result_to_dict() -> None:
    r = StageResult(stage_name="ingest", status=StageStatus.SUCCESS, duration_ms=15.5)
    d = r.to_dict()
    assert d["stage_name"] == "ingest"
    assert d["status"] == "success"
    assert d["duration_ms"] == 15.5


def test_pipeline_run_success_count() -> None:
    run = PipelineRun(pipeline_name="test", run_id="run-1")
    run.stages.append(StageResult("a", StageStatus.SUCCESS))
    run.stages.append(StageResult("b", StageStatus.SUCCESS))
    run.stages.append(StageResult("c", StageStatus.FAILED))
    assert run.success_count == 2
    assert run.failure_count == 1


def test_pipeline_run_total_duration() -> None:
    run = PipelineRun(pipeline_name="test", run_id="run-2")
    run.stages.append(StageResult("a", StageStatus.SUCCESS, duration_ms=10.0))
    run.stages.append(StageResult("b", StageStatus.SUCCESS, duration_ms=20.0))
    assert run.total_duration_ms == 30.0


def test_pipeline_monitor_record_run() -> None:
    monitor = PipelineMonitor()
    run = PipelineRun(pipeline_name="my_pipeline", run_id="r1")
    run.stages.append(StageResult("extract", StageStatus.SUCCESS, duration_ms=5.0))
    monitor.record_run(run)
    latest = monitor.latest_run("my_pipeline")
    assert latest is not None
    assert latest.run_id == "r1"


def test_pipeline_monitor_latest_run_missing() -> None:
    monitor = PipelineMonitor()
    assert monitor.latest_run("nonexistent") is None


def test_pipeline_monitor_runs_for() -> None:
    monitor = PipelineMonitor()
    run1 = PipelineRun(pipeline_name="pipe_x", run_id="a1")
    run2 = PipelineRun(pipeline_name="pipe_x", run_id="a2")
    monitor.record_run(run1)
    monitor.record_run(run2)
    runs = monitor.runs_for("pipe_x")
    assert len(runs) == 2


def test_pipeline_monitor_success_rate() -> None:
    monitor = PipelineMonitor()
    run = PipelineRun(pipeline_name="p", run_id="r1")
    run.stages.append(StageResult("a", StageStatus.SUCCESS, duration_ms=5.0))
    run.stages.append(StageResult("b", StageStatus.SUCCESS, duration_ms=5.0))
    monitor.record_run(run)
    rate = monitor.success_rate("p")
    assert rate == 1.0


def test_get_global_monitor_singleton() -> None:
    m1 = get_global_monitor()
    m2 = get_global_monitor()
    assert m1 is m2


def test_pipeline_run_stage_names() -> None:
    run = PipelineRun(pipeline_name="test", run_id="run-x")
    run.stages.append(StageResult("step1", StageStatus.SUCCESS))
    run.stages.append(StageResult("step2", StageStatus.SKIPPED))
    names = [s.stage_name for s in run.stages]
    assert names == ["step1", "step2"]
