"""Automated retraining pipeline for Eco-Track (Airflow-compatible DAG)."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

# Airflow is optional; this module also runs standalone via __main__
try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    AIRFLOW_AVAILABLE = True
except ImportError:
    AIRFLOW_AVAILABLE = False

DEFAULT_ARGS = {
    "owner": "eco-track",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def task_check_data_quality(**context: object) -> dict[str, int]:
    """Verify that enough activity records exist to warrant retraining."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from app.database import SessionLocal, ActivityRecord

    db = SessionLocal()
    try:
        count = db.query(ActivityRecord).count()
        logger.info("Activity records available: %d", count)
        if count < 100:
            raise ValueError(f"Insufficient data for retraining: {count} records")
        return {"record_count": count}
    finally:
        db.close()


def task_run_drift_detection(**context: object) -> list[dict]:
    """Run KS-test drift checks and log results."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from app.database import SessionLocal, ActivityRecord
    from app.monitoring import run_all_drift_checks

    db = SessionLocal()
    try:
        records = (
            db.query(ActivityRecord)
            .order_by(ActivityRecord.created_at.desc())
            .limit(500)
            .all()
        )
        raw_records = [
            {
                "transport_km": r.transport_km,
                "flight_hours": r.flight_hours,
                "electricity_kwh": r.electricity_kwh,
                "natural_gas_m3": r.natural_gas_m3,
                "meat_meals_per_week": r.meat_meals_per_week,
                "dairy_servings_per_day": r.dairy_servings_per_day,
                "recycling_rate": r.recycling_rate,
            }
            for r in records
        ]
        results = run_all_drift_checks(db, raw_records)
        drifted = [r["feature_name"] for r in results if r.get("drift_detected")]
        if drifted:
            logger.warning("Drift detected in features: %s", drifted)
        return results
    finally:
        db.close()


def task_retrain_model(**context: object) -> dict:
    """Retrain the model and persist updated artifacts."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from app.model import train_model

    metrics = train_model()
    logger.info("Retraining complete: R²=%.4f MAE=%.2f", metrics.get("r2", 0), metrics.get("mae", 0))
    return metrics


def task_validate_model(**context: object) -> bool:
    """Reject the new model if R² drops below threshold."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from app.model import get_metrics

    metrics = get_metrics()
    r2 = metrics.get("r2", 0)
    threshold = float(os.environ.get("MIN_MODEL_R2", "0.70"))
    if r2 < threshold:
        raise ValueError(f"Model R² {r2:.4f} below threshold {threshold}")
    logger.info("Model validated: R²=%.4f", r2)
    return True


if AIRFLOW_AVAILABLE:
    with DAG(
        dag_id="eco_track_retrain",
        default_args=DEFAULT_ARGS,
        description="Weekly Eco-Track model retraining pipeline",
        schedule="0 2 * * 1",  # Every Monday at 02:00 UTC
        start_date=datetime(2026, 1, 1),
        catchup=False,
        tags=["eco-track", "ml", "retraining"],
    ) as dag:
        check_data = PythonOperator(
            task_id="check_data_quality",
            python_callable=task_check_data_quality,
        )
        drift_check = PythonOperator(
            task_id="run_drift_detection",
            python_callable=task_run_drift_detection,
        )
        retrain = PythonOperator(
            task_id="retrain_model",
            python_callable=task_retrain_model,
        )
        validate = PythonOperator(
            task_id="validate_model",
            python_callable=task_validate_model,
        )
        check_data >> drift_check >> retrain >> validate


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Running retraining pipeline standalone")
    task_retrain_model()
    task_validate_model()
    logger.info("Pipeline complete")
