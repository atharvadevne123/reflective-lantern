"""Feature registry for tracking and versioning feature definitions.

Maintains a catalogue of named feature transformations with metadata
(description, version, expected dtype, min/max bounds), enabling
consistent feature reference across training and serving pipelines.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "FeatureDefinition",
    "FeatureRegistry",
    "get_global_registry",
]

_GLOBAL_REGISTRY: FeatureRegistry | None = None


@dataclass
class FeatureDefinition:
    """Metadata for a single feature.

    Attributes:
        name: Unique feature identifier (snake_case recommended).
        description: Human-readable description of the feature.
        dtype: Expected data type (``'float'``, ``'int'``, ``'str'``, etc.).
        version: Semantic version string of the feature definition.
        min_value: Expected minimum value (numeric features only).
        max_value: Expected maximum value (numeric features only).
        tags: Arbitrary labels for grouping or filtering features.
        deprecated: Whether this feature is deprecated.
    """

    name: str
    description: str = ""
    dtype: str = "float"
    version: str = "1.0.0"
    min_value: float | None = None
    max_value: float | None = None
    tags: list[str] = field(default_factory=list)
    deprecated: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "name": self.name,
            "description": self.description,
            "dtype": self.dtype,
            "version": self.version,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "tags": list(self.tags),
            "deprecated": self.deprecated,
        }


class FeatureRegistry:
    """In-memory registry of :class:`FeatureDefinition` objects.

    Supports registration, lookup, versioning, and grouped retrieval.
    """

    def __init__(self) -> None:
        """Initialise an empty feature registry."""
        self._features: dict[str, FeatureDefinition] = {}

    def register(
        self,
        name: str,
        description: str = "",
        dtype: str = "float",
        version: str = "1.0.0",
        min_value: float | None = None,
        max_value: float | None = None,
        tags: list[str] | None = None,
        deprecated: bool = False,
    ) -> FeatureDefinition:
        """Register a new feature definition.

        Args:
            name: Unique feature name.
            description: Human-readable description.
            dtype: Expected data type string.
            version: Semantic version.
            min_value: Lower bound for numeric validation.
            max_value: Upper bound for numeric validation.
            tags: Optional labels.
            deprecated: Mark as deprecated.

        Returns:
            The registered :class:`FeatureDefinition`.

        Raises:
            ValueError: If a feature with this name is already registered.
        """
        if name in self._features:
            raise ValueError(f"feature {name!r} is already registered")
        feat = FeatureDefinition(
            name=name,
            description=description,
            dtype=dtype,
            version=version,
            min_value=min_value,
            max_value=max_value,
            tags=tags or [],
            deprecated=deprecated,
        )
        self._features[name] = feat
        logger.debug("Registered feature: %s (v%s)", name, version)
        return feat

    def get(self, name: str) -> FeatureDefinition | None:
        """Return the :class:`FeatureDefinition` for *name*, or ``None``."""
        return self._features.get(name)

    def require(self, name: str) -> FeatureDefinition:
        """Return the :class:`FeatureDefinition` for *name*, raising if absent.

        Args:
            name: Feature name to look up.

        Raises:
            KeyError: If the feature is not registered.
        """
        feat = self._features.get(name)
        if feat is None:
            raise KeyError(f"feature {name!r} is not registered")
        return feat

    def update(self, name: str, **kwargs: Any) -> FeatureDefinition:
        """Update fields of an existing feature definition.

        Args:
            name: Feature to update.
            **kwargs: Fields to update (description, dtype, version, etc.).

        Returns:
            The updated :class:`FeatureDefinition`.

        Raises:
            KeyError: If the feature is not registered.
        """
        feat = self.require(name)
        for key, value in kwargs.items():
            if hasattr(feat, key):
                setattr(feat, key, value)
        return feat

    def deprecate(self, name: str) -> FeatureDefinition:
        """Mark a feature as deprecated.

        Args:
            name: Feature to deprecate.

        Returns:
            The updated :class:`FeatureDefinition`.
        """
        return self.update(name, deprecated=True)

    def by_tag(self, tag: str) -> list[FeatureDefinition]:
        """Return all features with the given tag.

        Args:
            tag: Tag to filter by.

        Returns:
            List of matching :class:`FeatureDefinition` objects.
        """
        return [f for f in self._features.values() if tag in f.tags]

    def by_dtype(self, dtype: str) -> list[FeatureDefinition]:
        """Return all features of the given dtype.

        Args:
            dtype: Data type to filter by.

        Returns:
            List of matching :class:`FeatureDefinition` objects.
        """
        return [f for f in self._features.values() if f.dtype == dtype]

    def active(self) -> list[FeatureDefinition]:
        """Return all non-deprecated features."""
        return [f for f in self._features.values() if not f.deprecated]

    def all(self) -> list[FeatureDefinition]:
        """Return all registered features (sorted by name)."""
        return sorted(self._features.values(), key=lambda f: f.name)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the registry to a JSON-compatible dict."""
        return {
            "feature_count": len(self._features),
            "active_count": len(self.active()),
            "features": [f.to_dict() for f in self.all()],
        }

    @property
    def feature_count(self) -> int:
        """Total number of registered features."""
        return len(self._features)


def get_global_registry() -> FeatureRegistry:
    """Return (and lazily create) the module-level global :class:`FeatureRegistry`."""
    global _GLOBAL_REGISTRY
    if _GLOBAL_REGISTRY is None:
        _GLOBAL_REGISTRY = FeatureRegistry()
    return _GLOBAL_REGISTRY
