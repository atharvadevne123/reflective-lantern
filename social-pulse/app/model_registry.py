"""Simple file-based model registry for tracking model versions."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

REGISTRY_PATH = Path("/tmp/social_pulse_models/registry.json")


def _load_registry() -> list[dict[str, Any]]:
    """Load the registry JSON, returning an empty list if missing."""
    if not REGISTRY_PATH.exists():
        return []
    try:
        with open(REGISTRY_PATH) as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Registry load failed: %s", exc)
        return []


def _save_registry(entries: list[dict[str, Any]]) -> None:
    """Persist *entries* to the registry JSON file."""
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(REGISTRY_PATH, "w") as fh:
            json.dump(entries, fh, indent=2)
    except OSError as exc:
        logger.error("Registry save failed: %s", exc)


def register_model(
    run_id: str,
    model_version: str,
    auc_roc: float,
    f1: float,
    train_samples: int,
    promoted: bool = False,
) -> dict[str, Any]:
    """Add a new model entry to the registry.

    Args:
        run_id: Unique run identifier from TrainResult.
        model_version: Semantic version string.
        auc_roc: AUC-ROC on the training run's validation set.
        f1: F1 score on the training run's validation set.
        train_samples: Number of training samples used.
        promoted: Whether this model is currently serving production traffic.

    Returns:
        The newly created registry entry dict.
    """
    entry: dict[str, Any] = {
        "run_id": run_id,
        "model_version": model_version,
        "auc_roc": round(auc_roc, 4),
        "f1": round(f1, 4),
        "train_samples": train_samples,
        "promoted": promoted,
        "registered_at": datetime.now(UTC).isoformat(),
    }
    entries = _load_registry()
    entries.append(entry)
    _save_registry(entries)
    logger.info("Registered model run_id=%s version=%s AUC=%.4f", run_id, model_version, auc_roc)
    return entry


def list_models() -> list[dict[str, Any]]:
    """Return all registered models, newest first.

    Returns:
        List of model entry dicts sorted by registration time descending.
    """
    return list(reversed(_load_registry()))


def get_latest_promoted() -> dict[str, Any] | None:
    """Return the most recently promoted model entry, or None.

    Returns:
        The promoted model dict, or None if no model is promoted.
    """
    for entry in reversed(_load_registry()):
        if entry.get("promoted"):
            return entry
    return None


def delete_model(run_id: str) -> bool:
    """Remove the registry entry with *run_id*.

    Args:
        run_id: The run ID of the model to remove.

    Returns:
        True if the entry was found and removed, False otherwise.
    """
    entries = _load_registry()
    new_entries = [e for e in entries if e["run_id"] != run_id]
    if len(new_entries) == len(entries):
        logger.warning("delete_model: run_id=%s not found", run_id)
        return False
    _save_registry(new_entries)
    logger.info("Deleted model run_id=%s", run_id)
    return True


def get_model_by_id(run_id: str) -> dict[str, Any] | None:
    """Return the registry entry for *run_id*, or None if not found.

    Args:
        run_id: The run ID to look up.

    Returns:
        The matching entry dict, or None if the run ID is not registered.
    """
    for entry in _load_registry():
        if entry["run_id"] == run_id:
            return entry
    return None


def model_count() -> int:
    """Return the total number of registered models.

    Returns:
        Integer count of all entries in the registry.
    """
    return len(_load_registry())


def promoted_count() -> int:
    """Return the number of models currently marked as promoted.

    Returns:
        Integer count of promoted model entries.
    """
    return sum(1 for e in _load_registry() if e.get("promoted"))


def promote_model(run_id: str) -> bool:
    """Mark the model with *run_id* as promoted and demote all others.

    Args:
        run_id: The run ID of the model to promote.

    Returns:
        True if the model was found and promoted, False otherwise.
    """
    entries = _load_registry()
    found = False
    for entry in entries:
        if entry["run_id"] == run_id:
            entry["promoted"] = True
            found = True
        else:
            entry["promoted"] = False
    if found:
        _save_registry(entries)
        logger.info("Promoted model run_id=%s", run_id)
    else:
        logger.warning("promote_model: run_id=%s not found", run_id)
    return found
