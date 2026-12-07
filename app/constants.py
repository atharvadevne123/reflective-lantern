"""Shared constants for the Logistics-Flow application.

Constant groups:
- Anomaly Detection: Z-score and IQR thresholds used by the anomaly detector.
- Drift Monitoring: Reference window size and KS-test p-value threshold.
- Energy / Building: Physical bounds for consumption, temperature, humidity,
  occupancy, and forecast horizon validation.
- Carbon Emission Factors: Regional grid intensity values (kg CO2 per kWh).
- Cache: Default TTL and maximum entry count for in-memory caches.
- API Rate Limiting: Default per-minute request cap enforced by middleware.
- Reporting Thresholds: Efficiency grade cut-offs (A/B/C) for reports.
- HTTP / API Defaults: Request timeout, batch size, and pagination page sizes.
"""

from __future__ import annotations

# ── Anomaly Detection ──────────────────────────────────────────────────────────
ZSCORE_THRESHOLD: float = 2.5
IQR_MULTIPLIER: float = 1.5
MIN_REFERENCE_SIZE: int = 4

# ── Drift Monitoring ──────────────────────────────────────────────────────────
REFERENCE_WINDOW_SIZE: int = 500
DRIFT_P_THRESHOLD: float = 0.05

# ── Energy / Building ─────────────────────────────────────────────────────────
MAX_CONSUMPTION_KWH: float = 10_000.0
MIN_CONSUMPTION_KWH: float = 0.0
MAX_TEMPERATURE_C: float = 60.0
MIN_TEMPERATURE_C: float = -50.0
MAX_HUMIDITY_PCT: float = 100.0
MIN_HUMIDITY_PCT: float = 0.0
MAX_OCCUPANCY: int = 10_000
MAX_FORECAST_HORIZON: int = 168  # hours (one week)

# ── Carbon Emission Factors (kg CO2 per kWh) ──────────────────────────────────
GRID_INTENSITY_KG_PER_KWH: dict[str, float] = {
    "northeast": 0.37,
    "midwest": 0.51,
    "south": 0.43,
    "west": 0.23,
    "texas": 0.40,
    "pacific_nw": 0.10,
    "new_england": 0.28,
    "mountain": 0.45,
    "southeast": 0.44,
    "florida": 0.42,
    "default": 0.40,
}

# ── Cache ─────────────────────────────────────────────────────────────────────
DEFAULT_CACHE_TTL_SECONDS: int = 30
DEFAULT_CACHE_MAX_SIZE: int = 500

# ── API Rate Limiting ─────────────────────────────────────────────────────────
DEFAULT_RATE_LIMIT_PER_MINUTE: int = 120

# ── Reporting Thresholds ──────────────────────────────────────────────────────
EFFICIENCY_GRADE_A_THRESHOLD: float = 0.80
EFFICIENCY_GRADE_B_THRESHOLD: float = 0.60
EFFICIENCY_GRADE_C_THRESHOLD: float = 0.40

# ── HTTP / API Defaults ──────────────────────────────────────────────────────
DEFAULT_REQUEST_TIMEOUT_SECONDS: float = 30.0
DEFAULT_MAX_BATCH_SIZE: int = 100
DEFAULT_PAGE_SIZE: int = 50
MAX_PAGE_SIZE: int = 500

# ── Input Validation ─────────────────────────────────────────────────────────
MAX_REGION_ID_LENGTH: int = 64
MAX_EMAIL_LENGTH: int = 254  # RFC 5321
MAX_STRING_INPUT_LENGTH: int = 1_000

# ── Circuit Breaker Defaults ──────────────────────────────────────────────────
DEFAULT_CB_FAILURE_THRESHOLD: int = 5
DEFAULT_CB_RECOVERY_TIMEOUT: float = 30.0

# ── Delivery / Logistics ─────────────────────────────────────────────────────
MAX_DELIVERY_MINUTES: int = 1_440  # 24 hours
MIN_DELIVERY_MINUTES: int = 1
MAX_DISTANCE_KM: float = 5_000.0
MAX_WEIGHT_KG: float = 10_000.0

# ── Model Metadata ────────────────────────────────────────────────────────────
MODEL_VERSION: str = "1.1.0"
CONFIDENCE_SCORE_DEFAULT: float = 0.5

# ── Retry Policy ─────────────────────────────────────────────────────────────
DEFAULT_RETRY_MAX_ATTEMPTS: int = 3
DEFAULT_RETRY_BACKOFF_SECONDS: float = 1.0
DEFAULT_RETRY_BACKOFF_MULTIPLIER: float = 2.0

# ── Monitoring / Alerting ─────────────────────────────────────────────────────
ALERT_LATENCY_THRESHOLD_MS: float = 500.0
ALERT_ERROR_RATE_THRESHOLD: float = 0.05
ALERT_DRIFT_SCORE_THRESHOLD: float = 0.7

# ── Feature Engineering ──────────────────────────────────────────────────────
MAX_LAG_FEATURES: int = 24
ROLLING_WINDOW_SIZES: tuple[int, ...] = (3, 6, 12, 24)
FOURIER_HARMONICS: int = 4

__all__ = [
    "ALERT_DRIFT_SCORE_THRESHOLD",
    "ALERT_ERROR_RATE_THRESHOLD",
    "ALERT_LATENCY_THRESHOLD_MS",
    "CONFIDENCE_SCORE_DEFAULT",
    "DEFAULT_RETRY_BACKOFF_MULTIPLIER",
    "DEFAULT_RETRY_BACKOFF_SECONDS",
    "DEFAULT_RETRY_MAX_ATTEMPTS",
    "FOURIER_HARMONICS",
    "MAX_LAG_FEATURES",
    "ROLLING_WINDOW_SIZES",
    "DEFAULT_CACHE_MAX_SIZE",
    "DEFAULT_CACHE_TTL_SECONDS",
    "DEFAULT_CB_FAILURE_THRESHOLD",
    "DEFAULT_CB_RECOVERY_TIMEOUT",
    "DEFAULT_MAX_BATCH_SIZE",
    "DEFAULT_PAGE_SIZE",
    "DEFAULT_RATE_LIMIT_PER_MINUTE",
    "DEFAULT_REQUEST_TIMEOUT_SECONDS",
    "DRIFT_P_THRESHOLD",
    "EFFICIENCY_GRADE_A_THRESHOLD",
    "EFFICIENCY_GRADE_B_THRESHOLD",
    "EFFICIENCY_GRADE_C_THRESHOLD",
    "GRID_INTENSITY_KG_PER_KWH",
    "IQR_MULTIPLIER",
    "MAX_CONSUMPTION_KWH",
    "MAX_DELIVERY_MINUTES",
    "MAX_DISTANCE_KM",
    "MAX_EMAIL_LENGTH",
    "MAX_FORECAST_HORIZON",
    "MAX_HUMIDITY_PCT",
    "MAX_OCCUPANCY",
    "MAX_PAGE_SIZE",
    "MAX_REGION_ID_LENGTH",
    "MAX_STRING_INPUT_LENGTH",
    "MAX_TEMPERATURE_C",
    "MAX_WEIGHT_KG",
    "MIN_CONSUMPTION_KWH",
    "MIN_DELIVERY_MINUTES",
    "MIN_HUMIDITY_PCT",
    "MIN_REFERENCE_SIZE",
    "MIN_TEMPERATURE_C",
    "MODEL_VERSION",
    "REFERENCE_WINDOW_SIZE",
    "ZSCORE_THRESHOLD",
]
