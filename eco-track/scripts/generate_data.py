"""Generate synthetic activity data for local development and testing."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def generate_dataset(n: int = 1000, seed: int = 42, output_path: str | None = None) -> pd.DataFrame:
    """Generate a synthetic activity dataset and optionally write it to disk."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "user_id": [f"user_{i:04d}" for i in range(n)],
            "transport_km": rng.exponential(scale=25, size=n).clip(0, 300).round(1),
            "flight_hours": rng.exponential(scale=1.5, size=n).clip(0, 20).round(2),
            "electricity_kwh": rng.normal(loc=350, scale=120, size=n).clip(50, 1200).round(1),
            "natural_gas_m3": rng.normal(loc=40, scale=20, size=n).clip(0, 200).round(1),
            "meat_meals_per_week": rng.uniform(0, 14, size=n).round(1),
            "dairy_servings_per_day": rng.uniform(0, 5, size=n).round(2),
            "recycling_rate": rng.uniform(0, 1, size=n).round(2),
        }
    )

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.endswith(".csv"):
            df.to_csv(path, index=False)
        else:
            df.to_json(path, orient="records", indent=2)
        logger.info("Dataset written to %s", path)

    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Generate synthetic Eco-Track activity data")
    parser.add_argument("-n", "--count", type=int, default=1000, help="Number of records")
    parser.add_argument("-s", "--seed", type=int, default=42)
    parser.add_argument(
        "-o", "--output", type=str, default=None, help="Output file path (.csv or .json)"
    )
    args = parser.parse_args()

    df = generate_dataset(n=args.count, seed=args.seed, output_path=args.output)
    if not args.output:
        print(df.head(5).to_string())
    logger.info("Generated %d records", len(df))


if __name__ == "__main__":
    main()
