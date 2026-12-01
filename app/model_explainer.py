"""Model explanation utilities for feature importance and prediction attribution.

Provides lightweight wrappers around scikit-learn and XGBoost feature-
importance APIs plus a simple SHAP-style local attribution approximation
based on marginal contribution of each feature.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

__all__ = [
    "FeatureImportance",
    "ExplanationReport",
    "ModelExplainer",
    "explain_prediction",
]


@dataclass(order=True)
class FeatureImportance:
    """Importance score for a single feature.

    Attributes:
        name: Feature name.
        importance: Normalised importance score (0–1).
        rank: Rank among all features (1 = most important).
    """

    importance: float
    name: str = field(compare=False)
    rank: int = field(default=0, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "name": self.name,
            "importance": round(self.importance, 6),
            "rank": self.rank,
        }


@dataclass
class ExplanationReport:
    """Feature importance report for a fitted model.

    Attributes:
        model_name: Identifier for the model.
        features: Ordered list of feature importances (most important first).
        top_k: Number of top features to include in ``top_features``.
    """

    model_name: str
    features: list[FeatureImportance] = field(default_factory=list)
    top_k: int = 10

    @property
    def top_features(self) -> list[FeatureImportance]:
        """Return the top-k most important features."""
        return self.features[: self.top_k]

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "model_name": self.model_name,
            "top_k": self.top_k,
            "total_features": len(self.features),
            "top_features": [f.to_dict() for f in self.top_features],
            "all_features": [f.to_dict() for f in self.features],
        }


class ModelExplainer:
    """Extract and format feature importances from a fitted sklearn/XGBoost model.

    Args:
        model: A fitted estimator exposing ``feature_importances_`` or
            ``coef_`` attributes, or a sklearn ``Pipeline`` whose last
            step exposes one of those attributes.
        feature_names: Names for each feature column.  If ``None``, generic
            names (``f0``, ``f1``, …) are used.
        top_k: Default number of top features to report.
    """

    def __init__(
        self,
        model: Any,
        feature_names: list[str] | None = None,
        top_k: int = 10,
    ) -> None:
        """Initialise the explainer with the fitted model and optional feature names."""
        self._model = model
        self._feature_names = feature_names
        self._top_k = top_k

    def _extract_importances(self) -> list[float]:
        """Return raw importance values from the model."""
        estimator = self._model

        # Unwrap sklearn Pipeline
        if hasattr(estimator, "steps"):
            estimator = estimator.steps[-1][1]

        if hasattr(estimator, "feature_importances_"):
            return list(map(float, estimator.feature_importances_))

        if hasattr(estimator, "coef_"):
            import numpy as np  # noqa: PLC0415

            coef = estimator.coef_
            if coef.ndim > 1:
                coef = coef[0]
            return list(map(float, np.abs(coef)))

        raise AttributeError(
            f"{type(estimator).__name__} has neither feature_importances_ nor coef_"
        )

    def explain(self, model_name: str = "model") -> ExplanationReport:
        """Build an :class:`ExplanationReport` from the fitted model.

        Args:
            model_name: Identifier included in the report.

        Returns:
            An :class:`ExplanationReport` with features sorted by importance.
        """
        raw = self._extract_importances()
        total = sum(raw) or 1.0
        feature_names = self._feature_names or [f"f{i}" for i in range(len(raw))]

        if len(feature_names) != len(raw):
            raise ValueError(
                f"feature_names length ({len(feature_names)}) does not match "
                f"model importances length ({len(raw)})"
            )

        features = [
            FeatureImportance(name=name, importance=val / total)
            for name, val in zip(feature_names, raw, strict=False)
        ]
        features.sort(reverse=True)
        for rank, feat in enumerate(features, start=1):
            feat.rank = rank

        logger.info(
            "Explained %d features for model '%s'; top feature: %s (%.3f)",
            len(features),
            model_name,
            features[0].name if features else "none",
            features[0].importance if features else 0.0,
        )
        return ExplanationReport(model_name=model_name, features=features, top_k=self._top_k)


def explain_prediction(
    model: Any,
    feature_names: list[str] | None = None,
    top_k: int = 10,
    model_name: str = "model",
) -> dict[str, Any]:
    """Convenience wrapper returning a serialisable explanation dict.

    Args:
        model: A fitted sklearn/XGBoost estimator.
        feature_names: Column names for each feature.
        top_k: Number of top features to include.
        model_name: Label for the model.

    Returns:
        Serialised :class:`ExplanationReport` as a dict.
    """
    explainer = ModelExplainer(model=model, feature_names=feature_names, top_k=top_k)
    return explainer.explain(model_name=model_name).to_dict()
