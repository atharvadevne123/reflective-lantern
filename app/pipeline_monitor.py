"""Pipeline health monitoring for ML training and serving pipelines.

Tracks stage execution times, success/failure counts, and provides
a simple dashboard for identifying bottlenecks in data pipelines.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "StageStatus",
    "StageResult",
    "PipelineRun",
    "PipelineMonitor",
    "get_global_monitor",
]

_GLOBAL_MONITOR: PipelineMonitor | None = None


class StageStatus(StrEnum):
    """Lifecycle status of a single pipeline stage."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StageResult:
    """Result of a single pipeline stage execution."""

    stage_name: str
    status: StageStatus
    duration_ms: float = 0.0
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the stage result to a JSON-compatible dict."""
        return {
            "stage_name": self.stage_name,
            "status": self.status.value,
            "duration_ms": round(self.duration_ms, 3),
            "error": self.error,
            "metadata": self.metadata,
        }


@dataclass
class PipelineRun:
    """Record of a complete pipeline execution."""

    pipeline_name: str
    run_id: str
    stages: list[StageResult] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)
    end_time: float = 0.0

    @property
    def total_duration_ms(self) -> float:
        """Sum of all stage durations in milliseconds."""
        return sum(s.duration_ms for s in self.stages)

    @property
    def success_count(self) -> int:
        """Number of stages that completed with SUCCESS status."""
        return sum(1 for s in self.stages if s.status == StageStatus.SUCCESS)

    @property
    def failure_count(self) -> int:
        """Number of stages that completed with FAILED status."""
        return sum(1 for s in self.stages if s.status == StageStatus.FAILED)

    @property
    def is_successful(self) -> bool:
        """Return True if the run has stages and none failed."""
        return self.failure_count == 0 and len(self.stages) > 0

    def add_stage(self, result: StageResult) -> None:
        """Append a stage result to this pipeline run."""
        self.stages.append(result)

    def finish(self) -> None:
        """Mark the run as finished by recording the end timestamp."""
        self.end_time = time.time()

    def to_dict(self) -> dict[str, Any]:
        """Serialise the pipeline run summary to a JSON-compatible dict."""
        return {
            "pipeline_name": self.pipeline_name,
            "run_id": self.run_id,
            "total_duration_ms": round(self.total_duration_ms, 3),
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "is_successful": self.is_successful,
            "stages": [s.to_dict() for s in self.stages],
        }


class PipelineMonitor:
    """Registry of pipeline runs with aggregation and query capabilities."""

    def __init__(self) -> None:
        """Initialise an empty pipeline monitor."""
        self._runs: list[PipelineRun] = []

    def record_run(self, run: PipelineRun) -> None:
        """Add a completed run to the monitor."""
        self._runs.append(run)
        logger.debug(
            "Recorded run %s for pipeline %s (success=%s)",
            run.run_id,
            run.pipeline_name,
            run.is_successful,
        )

    def runs_for(self, pipeline_name: str) -> list[PipelineRun]:
        """Return all runs for the given pipeline."""
        return [r for r in self._runs if r.pipeline_name == pipeline_name]

    def latest_run(self, pipeline_name: str) -> PipelineRun | None:
        """Return the most recently recorded run for a pipeline."""
        runs = self.runs_for(pipeline_name)
        return runs[-1] if runs else None

    def success_rate(self, pipeline_name: str) -> float:
        """Return success rate (0.0–1.0) for the given pipeline."""
        runs = self.runs_for(pipeline_name)
        if not runs:
            return 0.0
        return sum(1 for r in runs if r.is_successful) / len(runs)

    def slowest_stage(self, pipeline_name: str) -> str | None:
        """Return the name of the stage with the highest mean duration."""
        runs = self.runs_for(pipeline_name)
        if not runs:
            return None
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        for run in runs:
            for stage in run.stages:
                totals[stage.stage_name] = totals.get(stage.stage_name, 0.0) + stage.duration_ms
                counts[stage.stage_name] = counts.get(stage.stage_name, 0) + 1
        means = {name: totals[name] / counts[name] for name in totals}
        return max(means, key=lambda k: means[k]) if means else None

    def reset(self) -> None:
        """Clear all recorded runs."""
        self._runs.clear()

    def summary(self) -> dict[str, Any]:
        """Return aggregate statistics across all pipelines."""
        pipeline_names = list({r.pipeline_name for r in self._runs})
        return {
            "total_runs": len(self._runs),
            "pipelines": {
                name: {
                    "run_count": len(self.runs_for(name)),
                    "success_rate": round(self.success_rate(name), 4),
                    "slowest_stage": self.slowest_stage(name),
                }
                for name in sorted(pipeline_names)
            },
        }


def get_global_monitor() -> PipelineMonitor:
    """Return (and lazily create) the module-level global :class:`PipelineMonitor`."""
    global _GLOBAL_MONITOR
    if _GLOBAL_MONITOR is None:
        _GLOBAL_MONITOR = PipelineMonitor()
    return _GLOBAL_MONITOR
