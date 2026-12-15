"""Simple file-based model registry for Eco-Track versioned artifacts."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

REGISTRY_PATH = Path("/tmp/eco_track_model_registry.json")


@dataclass
class ModelEntry:
    """Metadata for a single registered model version."""

    version: str
    artifact_path: str
    registered_at: str
    metrics: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    is_active: bool = False


class ModelRegistry:
    """Lightweight JSON-backed model registry.

    Tracks multiple model versions and which one is currently active.
    """

    def __init__(self, registry_path: Path | None = None) -> None:
        self.registry_path = registry_path or REGISTRY_PATH
        self._entries: dict[str, ModelEntry] = {}
        self._load()

    def _load(self) -> None:
        """Load registry from disk."""
        if not self.registry_path.exists():
            return
        try:
            with open(self.registry_path) as f:
                data = json.load(f)
            self._entries = {k: ModelEntry(**v) for k, v in data.items()}
            logger.info("Loaded %d entries from registry", len(self._entries))
        except Exception:  # noqa: BLE001
            logger.exception("Failed to load model registry")

    def _save(self) -> None:
        """Persist registry to disk."""
        try:
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.registry_path, "w") as f:
                json.dump({k: asdict(v) for k, v in self._entries.items()}, f, indent=2)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to save model registry")

    def register(
        self,
        version: str,
        artifact_path: str,
        metrics: dict[str, float] | None = None,
        tags: list[str] | None = None,
    ) -> ModelEntry:
        """Register a new model version.

        Args:
            version: Semantic version string (e.g. '1.2.0').
            artifact_path: Path to the model joblib file.
            metrics: Training metrics dict (r2, mae, etc.).
            tags: Optional descriptive tags.

        Returns:
            The created ModelEntry.
        """
        entry = ModelEntry(
            version=version,
            artifact_path=artifact_path,
            registered_at=datetime.now(UTC).isoformat(),
            metrics=metrics or {},
            tags=tags or [],
            is_active=False,
        )
        self._entries[version] = entry
        self._save()
        logger.info("Registered model version %s", version)
        return entry

    def promote(self, version: str) -> None:
        """Mark *version* as the active model and demote all others."""
        if version not in self._entries:
            raise KeyError(f"Model version {version} not found in registry")
        for entry in self._entries.values():
            entry.is_active = False
        self._entries[version].is_active = True
        self._save()
        logger.info("Promoted model version %s to active", version)

    def get_active(self) -> ModelEntry | None:
        """Return the currently active model entry, or None."""
        for entry in self._entries.values():
            if entry.is_active:
                return entry
        return None

    def list_versions(self) -> list[ModelEntry]:
        """Return all registered versions sorted by registration time."""
        return sorted(self._entries.values(), key=lambda e: e.registered_at, reverse=True)
