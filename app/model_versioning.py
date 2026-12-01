"""Model version management for ML lifecycle tracking.

Tracks registered model versions, their metadata, and promotion
state (staging → production → archived) for reproducible deployments.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "ModelStage",
    "ModelVersion",
    "ModelVersionRegistry",
]


class ModelStage(StrEnum):
    """Lifecycle stage of a registered model version."""

    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


@dataclass
class ModelVersion:
    """Metadata for a single registered model version."""

    model_name: str
    version: str
    stage: ModelStage = ModelStage.STAGING
    description: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    artifact_uri: str = ""

    def promote(self, stage: ModelStage) -> None:
        """Move this version to the given lifecycle *stage*."""
        self.stage = stage
        logger.debug("Promoted %s v%s to %s", self.model_name, self.version, stage.value)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "model_name": self.model_name,
            "version": self.version,
            "stage": self.stage.value,
            "description": self.description,
            "metrics": self.metrics,
            "tags": self.tags,
            "artifact_uri": self.artifact_uri,
        }


class ModelVersionRegistry:
    """In-memory registry of :class:`ModelVersion` objects."""

    def __init__(self) -> None:
        """Initialise an empty version registry."""
        self._versions: dict[str, list[ModelVersion]] = {}

    def register(
        self,
        model_name: str,
        version: str,
        description: str = "",
        metrics: dict[str, float] | None = None,
        tags: dict[str, str] | None = None,
        artifact_uri: str = "",
    ) -> ModelVersion:
        """Register a new model version."""
        mv = ModelVersion(
            model_name=model_name,
            version=version,
            description=description,
            metrics=metrics or {},
            tags=tags or {},
            artifact_uri=artifact_uri,
        )
        self._versions.setdefault(model_name, []).append(mv)
        logger.debug("Registered %s v%s", model_name, version)
        return mv

    def get(self, model_name: str, version: str) -> ModelVersion | None:
        """Return the specific version, or None."""
        for mv in self._versions.get(model_name, []):
            if mv.version == version:
                return mv
        return None

    def latest(self, model_name: str) -> ModelVersion | None:
        """Return the most recently registered version."""
        versions = self._versions.get(model_name, [])
        return versions[-1] if versions else None

    def production(self, model_name: str) -> ModelVersion | None:
        """Return the current production version, or None."""
        for mv in reversed(self._versions.get(model_name, [])):
            if mv.stage == ModelStage.PRODUCTION:
                return mv
        return None

    def promote(self, model_name: str, version: str, stage: ModelStage) -> ModelVersion:
        """Promote a version to a new stage.

        Raises:
            KeyError: If the model/version is not found.
        """
        mv = self.get(model_name, version)
        if mv is None:
            raise KeyError(f"model {model_name!r} version {version!r} not found")
        mv.promote(stage)
        return mv

    def all_versions(self, model_name: str) -> list[ModelVersion]:
        """Return all versions for the given model."""
        return list(self._versions.get(model_name, []))

    def by_stage(self, model_name: str, stage: ModelStage) -> list[ModelVersion]:
        """Return versions filtered by stage."""
        return [mv for mv in self._versions.get(model_name, []) if mv.stage == stage]

    def model_names(self) -> list[str]:
        """Return sorted list of registered model names."""
        return sorted(self._versions.keys())

    def to_dict(self) -> dict[str, Any]:
        """Serialise registry to a JSON-compatible dict."""
        return {
            name: [mv.to_dict() for mv in versions]
            for name, versions in sorted(self._versions.items())
        }
