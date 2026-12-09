import json
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path("results")
OUTPUT_DIR = RESULTS_DIR / "experiment_summary"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load tuning results
tuning_file = RESULTS_DIR / "rf_tuning" / "tuning_results.csv"
tuning_results = pd.read_csv(tuning_file)

# Load best parameters
best_params_file = RESULTS_DIR / "rf_tuning" / "best_parameters.json"
with open(best_params_file, "r") as file:
    best_params = json.load(file)

# Load baseline test metrics
baseline_file = RESULTS_DIR / "rf_baseline" / "metrics.json"
with open(baseline_file, "r") as file:
    test_metrics = json.load(file)

# Display tuning results
print("\n=== Random Forest Hyperparameter Tuning ===")
print(tuning_results.to_string(index=False))

print("\n=== Best Parameters ===")
print(json.dumps(best_params, indent=4))

print("\n=== Final Test Metrics ===")
print(json.dumps(test_metrics, indent=4))

# Save tuning results as a clean CSV
tuning_results.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

# Create experiment summary
summary = {
    "model": "Random Forest Classifier",
    "dataset": "Microtubule States Simulation Dataset",
    "features": [
        "length_um_observed",
        "velocity_um_per_min",
        "previous_velocity_um_per_min",
        "rolling_mean_velocity_um_per_min",
        "rolling_std_velocity_um_per_min"
    ],
    "best_parameters": best_params,
    "test_metrics": test_metrics,
    "selection_reason": (
        "Selected because it achieved the highest validation "
        "macro F1-score among the tested configurations."
    )
}

with open(OUTPUT_DIR / "experiment_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

print("\nExperiment summary files created in:")
print(OUTPUT_DIR)