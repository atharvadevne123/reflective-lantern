"""Application configuration loaded from environment variables."""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Eco-Track application settings.

    All values can be overridden via environment variables or a `.env` file.
    """

    database_url: str = "sqlite:///./eco_track.db"
    model_path: str = "/tmp/eco_track_model.joblib"
    metrics_path: str = "/tmp/eco_track_metrics.json"
    min_model_r2: float = 0.70
    cors_origins: str = "*"
    log_level: str = "INFO"
    rate_limit_rpm: int = 60
    model_version: str = "1.0.0"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings singleton."""
    settings = Settings()
    logger.info(
        "Settings loaded: db=%s model=%s",
        settings.database_url[:30],
        settings.model_path,
    )
    return settings
