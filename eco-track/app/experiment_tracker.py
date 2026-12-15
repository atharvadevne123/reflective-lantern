"""Lightweight experiment tracking for Eco-Track model runs."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

EXPERIMENT_LOG_PATH = Path("/tmp/eco_track_experiments.jsonl")


@dataclass
class ExperimentRun:
    """Stores metadata and metrics for a single training run."""

    run_id: str
    model_name: str
    start_time: float
    end_time: float | None = None
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float | None:
        """Return training duration in seconds, or None if not finished."""
        if self.end_time is None:
            return None
        return round(self.end_time - self.start_time, 2)


class ExperimentTracker:
    """Log training runs to a JSONL file for lightweight experiment tracking."""

    def __init__(self, log_path: Path | None = None) -> None:
        self.log_path = log_path or EXPERIMENT_LOG_PATH

    def start_run(
        self,
        model_name: str,
        params: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> ExperimentRun:
        """Create and return a new experiment run."""
        run = ExperimentRun(
            run_id=f"run_{int(time.time() * 1000)}",
            model_name=model_name,
            start_time=time.time(),
            params=params or {},
            tags=tags or [],
        )
        logger.info("Started experiment run %s for model %s", run.run_id, model_name)
        return run

    def end_run(self, run: ExperimentRun, metrics: dict[str, float]) -> None:
        """Finalise a run with metrics and append it to the log file."""
        run.end_time = time.time()
        run.metrics = metrics
        self._append(run)
        logger.info(
            "Run %s finished in %.2fs: %s",
            run.run_id,
            run.duration_seconds or 0,
            metrics,
        )

    def _append(self, run: ExperimentRun) -> None:
        try:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(asdict(run)) + "\n")
        except Exception:  # noqa: BLE001
            logger.exception("Failed to write experiment run %s", run.run_id)

    def load_runs(self) -> list[dict[str, Any]]:
        """Return all logged runs from the JSONL file."""
        if not self.log_path.exists():
            return []
        runs = []
        try:
            with open(self.log_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        runs.append(json.loads(line))
        except Exception:  # noqa: BLE001
            logger.exception("Failed to load experiment runs")
        return runs


_tracker: ExperimentTracker | None = None


def get_tracker() -> ExperimentTracker:
    """Return the global singleton ExperimentTracker."""
    global _tracker
    if _tracker is None:
        _tracker = ExperimentTracker()
    return _tracker
