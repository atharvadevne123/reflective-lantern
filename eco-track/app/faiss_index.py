"""FAISS-based nearest-neighbour index for similar activity profile retrieval."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

INDEX_PATH = Path("/tmp/eco_track_faiss.pkl")

# Lazy import of faiss to avoid import errors when not installed
try:
    import faiss

    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("faiss-cpu not installed; similarity search is unavailable")


class ActivityIndex:
    """In-memory FAISS flat-L2 index over normalised activity feature vectors."""

    def __init__(self, dim: int = 7) -> None:
        self.dim = dim
        self.index: Any = None
        self.records: list[dict[str, Any]] = []
        self._build_empty()

    def _build_empty(self) -> None:
        """Initialise an empty FAISS FlatL2 index."""
        if not FAISS_AVAILABLE:
            return
        self.index = faiss.IndexFlatL2(self.dim)

    def _record_to_vector(self, record: dict[str, float]) -> np.ndarray:
        """Convert a raw activity dict to a normalised float32 vector."""
        keys = [
            "transport_km",
            "flight_hours",
            "electricity_kwh",
            "natural_gas_m3",
            "meat_meals_per_week",
            "dairy_servings_per_day",
            "recycling_rate",
        ]
        vec = np.array([float(record.get(k, 0.0)) for k in keys], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def add(self, records: list[dict[str, Any]]) -> None:
        """Add a batch of activity records to the index."""
        if not FAISS_AVAILABLE or not records:
            return
        vectors = np.vstack([self._record_to_vector(r) for r in records])
        self.index.add(vectors)
        self.records.extend(records)
        logger.info("FAISS index now contains %d records", len(self.records))

    def search(self, query: dict[str, float], k: int = 5) -> tuple[list[dict], list[float]]:
        """Return the *k* most similar activity profiles and their L2 distances."""
        if not FAISS_AVAILABLE or self.index is None or len(self.records) == 0:
            return [], []

        vec = self._record_to_vector(query).reshape(1, -1)
        actual_k = min(k, len(self.records))
        distances, indices = self.index.search(vec, actual_k)
        results = [self.records[i] for i in indices[0] if i < len(self.records)]
        return results, distances[0].tolist()

    def save(self, path: Path | None = None) -> None:
        """Persist the index to disk."""
        target = path or INDEX_PATH
        if not FAISS_AVAILABLE:
            return
        try:
            with open(target, "wb") as f:
                pickle.dump(
                    {"index": faiss.serialize_index(self.index), "records": self.records}, f
                )
            logger.info("FAISS index saved to %s", target)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to save FAISS index")

    def load(self, path: Path | None = None) -> None:
        """Load a persisted index from disk."""
        target = path or INDEX_PATH
        if not FAISS_AVAILABLE or not target.exists():
            return
        try:
            with open(target, "rb") as f:
                data = pickle.load(f)
            self.index = faiss.deserialize_index(data["index"])
            self.records = data["records"]
            logger.info("FAISS index loaded: %d records", len(self.records))
        except Exception:  # noqa: BLE001
            logger.exception("Failed to load FAISS index; starting fresh")
            self._build_empty()


_activity_index: ActivityIndex | None = None


def get_activity_index() -> ActivityIndex:
    """Return the global singleton ActivityIndex, loading from disk if needed."""
    global _activity_index
    if _activity_index is None:
        _activity_index = ActivityIndex()
        _activity_index.load()
    return _activity_index
