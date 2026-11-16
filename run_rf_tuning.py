import json
from pathlib import Path

import pandas as pd

from microtubule_rfml import extract_features, train_random_forest, evaluate_model

DATA_DIR = Path(".")
RESULTS_DIR = Path("results/rf_tuning")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(DATA_DIR / "microtubule_train1.csv")
val_df = pd.read_csv(DATA_DIR / "microtubule_validation1.csv")

train_features = extract_features(train_df)
val_features = extract_features(val_df)

candidates = [
    {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 2},
    {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 2},
    {"n_estimators": 500, "max_depth": 10, "min_samples_leaf": 2},
    {"n_estimators": 300, "max_depth": 20, "min_samples_leaf": 2},
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2},
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 5},
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 10},
]

results = []

for i, params in enumerate(candidates, start=1):
    print(f"\nExperiment {i}/{len(candidates)}")
    print(f"Parameters: {params}")

    model = train_random_forest(
        train_features,
        random_state=602,
        **params,
    )

    metrics = evaluate_model(model, val_features)

    result = {
        **params,
        "validation_accuracy": metrics["accuracy"],
        "validation_macro_precision": metrics["precision_macro"],
        "validation_macro_recall": metrics["recall_macro"],
        "validation_macro_f1": metrics["f1_macro"],
    }

    results.append(result)

    print(f"Validation Accuracy: {metrics['accuracy']:.4f}")
    print(f"Validation Macro F1: {metrics['f1_macro']:.4f}")
    

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="validation_macro_f1",
    ascending=False,
)

results_df.to_csv(
    RESULTS_DIR / "tuning_results.csv",
    index=False,
)

best = results_df.iloc[0].to_dict()

with open(RESULTS_DIR / "best_parameters.json", "w") as f:
    json.dump(best, f, indent=4)

print("\n===== TUNING RESULTS =====")
print(results_df.to_string(index=False))

print("\n===== BEST PARAMETERS =====")
print(best)

print(f"\nResults saved to: {RESULTS_DIR.resolve()}")