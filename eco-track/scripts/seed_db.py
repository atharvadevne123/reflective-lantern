"""Seed the database with synthetic activity records for development."""

from __future__ import annotations

import argparse
import logging
import os
import sys

logger = logging.getLogger(__name__)


def seed(n: int = 100, seed_val: int = 42) -> None:
    """Generate and persist *n* synthetic activity records."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from app.database import ActivityRecord, SessionLocal, create_tables
    from app.model import predict
    from scripts.generate_data import generate_dataset

    create_tables()
    df = generate_dataset(n=n, seed=seed_val)
    db = SessionLocal()

    try:
        for _, row in df.iterrows():
            raw = {
                "transport_km": float(row["transport_km"]),
                "flight_hours": float(row["flight_hours"]),
                "electricity_kwh": float(row["electricity_kwh"]),
                "natural_gas_m3": float(row["natural_gas_m3"]),
                "meat_meals_per_week": float(row["meat_meals_per_week"]),
                "dairy_servings_per_day": float(row["dairy_servings_per_day"]),
                "recycling_rate": float(row["recycling_rate"]),
            }
            try:
                result = predict(raw)
                record = ActivityRecord(
                    user_id=str(row["user_id"]),
                    activity_type="synthetic",
                    **raw,
                    predicted_co2_kg=result["predicted_co2_kg"],
                    sustainability_score=result["sustainability_score"],
                    model_version=result["model_version"],
                )
                db.add(record)
            except Exception:  # noqa: BLE001
                logger.exception("Failed to seed record for user %s", row["user_id"])

        db.commit()
        logger.info("Seeded %d activity records", n)
    finally:
        db.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Seed Eco-Track database with synthetic data")
    parser.add_argument("-n", "--count", type=int, default=100, help="Number of records to seed")
    parser.add_argument("-s", "--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    seed(n=args.count, seed_val=args.seed)


if __name__ == "__main__":
    main()
