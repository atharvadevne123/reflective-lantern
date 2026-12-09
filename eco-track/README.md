# Eco-Track

> ML-powered carbon footprint estimation and sustainability scoring API

[![CI](https://github.com/atharvadevne123/reflective-lantern/actions/workflows/ci.yml/badge.svg)](https://github.com/atharvadevne123/reflective-lantern/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

Eco-Track estimates annual carbon footprint (kg CO₂-equivalent) from weekly/monthly activity data — transportation, energy consumption, diet, and waste habits — and returns a **0–100 sustainability score**.

The prediction engine uses a **XGBoost + Random Forest voting ensemble** trained on synthetic activity profiles and a **5-step sklearn Pipeline** that computes per-category emission factors, ratio features, and standardises all inputs. KS-test based drift monitoring alerts when incoming data shifts away from the training distribution.

### Key features

| Feature | Details |
|---|---|
| Ensemble model | XGBoost + RandomForest voting regressor |
| Feature pipeline | 5-step sklearn Pipeline (EmissionCalc → RatioFeatures → Select → Scale) |
| Drift monitoring | KS-test per feature with auto-persist to PostgreSQL |
| FAISS retrieval | Nearest-neighbour lookup for similar activity profiles |
| Auto-retraining | Airflow-compatible DAG with model quality gate (R² threshold) |
| Persistence | SQLAlchemy + PostgreSQL (or SQLite for dev) |

---

## Quick Start

### Local (SQLite)

```bash
cd eco-track
cp .env.example .env
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive API.

### Docker

```bash
docker compose up --build
```

---

## API Reference

### POST `/api/v1/predict`

Predict annual CO₂ footprint.

**Request body:**
```json
{
  "user_id": "alice",
  "transport_km": 50,
  "flight_hours": 2,
  "electricity_kwh": 300,
  "natural_gas_m3": 35,
  "meat_meals_per_week": 5,
  "dairy_servings_per_day": 2,
  "recycling_rate": 0.6
}
```

**Response:**
```json
{
  "predicted_co2_kg": 7342.5,
  "sustainability_score": 42.0,
  "model_version": "1.0.0",
  "input_hash": "a1b2c3d4"
}
```

### GET `/health`

Returns `{"status": "ok", "version": "1.0.0"}`.

### GET `/api/v1/metrics`

Returns the latest model training metrics (R², MAE, CV scores).

### POST `/api/v1/drift`

Run KS-test drift detection against the last 500 activity records.

### POST `/api/v1/retrain`

Trigger a synchronous model retraining run.

---

## Architecture

```
Client
  │
  ▼
FastAPI (app/main.py)
  │
  ├── Feature Pipeline (app/features.py)
  │     EmissionCalculator → RatioFeatures → FeatureSelector → StandardScaler
  │
  ├── Ensemble Model (app/model.py)
  │     XGBoost + RandomForest VotingRegressor
  │
  ├── Monitoring (app/monitoring.py)
  │     KS-test drift detection, prediction logging
  │
  └── Database (app/database.py)
        SQLAlchemy → PostgreSQL / SQLite
```

---

## Setup

### Prerequisites

- Python 3.11+
- PostgreSQL 15+ (or SQLite for dev)
- Docker & Docker Compose (optional)

### Environment variables

Copy `.env.example` to `.env` and edit as needed. Key variables:

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./eco_track.db` | Database connection string |
| `MODEL_PATH` | `/app/models/eco_track_model.joblib` | Path to saved model |
| `MIN_MODEL_R2` | `0.70` | Minimum R² for retraining acceptance |

---

## Testing

```bash
pip install -r requirements.txt
pytest tests/ -v --tb=short --cov=app
```

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

MIT © 2026 Reflective Lantern
