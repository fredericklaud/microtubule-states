"""Compare frozen-pilot feature distributions with the original training splits.

Run from microtubule-states root: python scripts/compare_dryad_features.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from run_dryad_frozen_pilot import DRYAD, prepare_records
from train_microtubule_models import FEATURES, observed_features, valid_endpoint_mask

DATA = Path("datasets/literature_guided_200")
OUTPUT = Path("results/dryad_pilot/frozen_transfer/feature_distribution_comparison.csv")


def input_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = observed_features(frame)
    return features.loc[valid_endpoint_mask(frame, 16), list(FEATURES)]


def main() -> None:
    real, _ = prepare_records(DRYAD, offset_um=0.5)
    experimental = input_features(real)
    rows = []

    for regime in ("A", "B"):
        training_path = DATA / f"regime_{regime}" / "train.csv"
        synthetic = pd.read_csv(
            training_path,
            usecols=["trajectory_id", "time_min", "length_um_observed"],
        )
        training = input_features(synthetic)

        for feature in FEATURES:
            low, median, high = np.quantile(training[feature], [0.05, 0.50, 0.95])
            real_median = float(experimental[feature].median())
            outside = float(
                ((experimental[feature] < low) | (experimental[feature] > high)).mean()
            )
            rows.append(
                {
                    "trained_on": regime,
                    "feature": feature,
                    "synthetic_median": round(float(median), 4),
                    "real_median": round(real_median, 4),
                    "synthetic_5th": round(float(low), 4),
                    "synthetic_95th": round(float(high), 4),
                    "real_outside_synthetic_5th_95th_pct": round(outside * 100, 1),
                }
            )

    result = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    print(result.to_string(index=False))
    print(f"\nSaved: {OUTPUT}")
    print("Note: Synthetic ranges are descriptive; they are not biological labels or accuracy estimates.")


if __name__ == "__main__":
    main()
