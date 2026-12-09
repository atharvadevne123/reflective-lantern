# Changelog

All notable changes to Eco-Track are documented here.

## [1.0.0] — 2026-12-09

### Added
- FastAPI application with `/api/v1/predict`, `/health`, `/api/v1/metrics`,
  `/api/v1/drift`, `/api/v1/retrain`, and `/version` endpoints
- XGBoost + RandomForest voting ensemble for annual CO₂ prediction
- 5-step sklearn feature pipeline: EmissionCalculator, RatioFeatures,
  FeatureSelector, StandardScaler
- Sustainability score (0–100) derived from IPCC emission benchmarks
- KS-test drift detection for all 7 input features with PostgreSQL persistence
- Prediction audit log stored in `prediction_logs` table
- Airflow-compatible retraining pipeline with model quality gate
- FAISS similarity index for nearest-neighbour activity profile retrieval
- Pydantic v2 request/response schemas with field validation
- SQLAlchemy 2.x models for `activity_records`, `prediction_logs`, `drift_reports`
- Correlation ID middleware and response-time header
- Docker + docker-compose with PostgreSQL 15
- GitHub Actions CI: ruff lint, format check, mypy, pytest + coverage
- Full test suite: API, model, features, monitoring, schemas, FAISS
- Pre-commit hooks (ruff, trailing-whitespace, end-of-file-fixer)
- Makefile with `install`, `test`, `lint`, `format`, `run`, `docker-build`
