
"""Run the baseline Random Forest microtubule state experiment."""

import json
from pathlib import Path

import pandas as pd

from microtubule_rfml import (
    FEATURE_COLUMNS,
    extract_features,
    train_random_forest,
    evaluate_model,
)

# Dataset paths
TRAIN_PATH = Path("microtubule_train1.csv")
VALIDATION_PATH = Path("microtubule_validation1.csv")
TEST_PATH = Path("microtubule_test1.csv")

OUTPUT_DIR = Path("results/rf_baseline")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 60)
    print("MICROTUBULE STATES - RANDOM FOREST BASELINE")
    print("=" * 60)

    # 1. Load datasets
    print("\nLoading datasets...")
    train_raw = pd.read_csv(TRAIN_PATH)
    validation_raw = pd.read_csv(VALIDATION_PATH)
    test_raw = pd.read_csv(TEST_PATH)

    print(f"Raw training samples:   {len(train_raw):,}")
    print(f"Raw validation samples: {len(validation_raw):,}")
    print(f"Raw testing samples:    {len(test_raw):,}")

    # 2. Extract features independently per split
    print("\nExtracting features...")
    train_data = extract_features(train_raw)
    validation_data = extract_features(validation_raw)
    test_data = extract_features(test_raw)

    print(f"Training samples after feature extraction:   {len(train_data):,}")
    print(f"Validation samples after feature extraction: {len(validation_data):,}")
    print(f"Testing samples after feature extraction:    {len(test_data):,}")

    # 3. Train Random Forest
    print("\nTraining Random Forest...")
    model = train_random_forest(
        train_data,
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        random_state=602,
    )

    print("Training completed.")

    # 4. Evaluate validation and test datasets
    print("\nEvaluating validation dataset...")
    validation_metrics = evaluate_model(model, validation_data)

    print("\nEvaluating test dataset...")
    test_metrics = evaluate_model(model, test_data)

    # 5. Display metrics
    for split_name, metrics in [
        ("VALIDATION", validation_metrics),
        ("TEST", test_metrics),
    ]:
        print("\n" + "=" * 60)
        print(f"{split_name} RESULTS")
        print("=" * 60)

        print(f"Accuracy:        {metrics['accuracy']:.4f}")
        print(f"Macro Precision: {metrics['precision_macro']:.4f}")
        print(f"Macro Recall:    {metrics['recall_macro']:.4f}")
        print(f"Macro F1-score:  {metrics['f1_macro']:.4f}")

        print("\nClassification Report:")
        report = pd.DataFrame(metrics["classification_report"]).transpose()
        print(report.round(4))

        print("\nConfusion Matrix")
        print("State order: growing, paused, shortening")
        print(metrics["confusion_matrix"])

        print("\nFeature Importance:")
        print(metrics["feature_importance"].round(4).to_string(index=False))

    # 6. Save metrics
    results = {
        "experiment": "rf_baseline",
        "model_parameters": {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "random_state": 602,
        },
        "validation": {
            "accuracy": float(validation_metrics["accuracy"]),
            "precision_macro": float(validation_metrics["precision_macro"]),
            "recall_macro": float(validation_metrics["recall_macro"]),
            "f1_macro": float(validation_metrics["f1_macro"]),
        },
        "test": {
            "accuracy": float(test_metrics["accuracy"]),
            "precision_macro": float(test_metrics["precision_macro"]),
            "recall_macro": float(test_metrics["recall_macro"]),
            "f1_macro": float(test_metrics["f1_macro"]),
        },
    }

    with open(OUTPUT_DIR / "metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    validation_metrics["feature_importance"].to_csv(
        OUTPUT_DIR / "feature_importance.csv", index=False
    )

    print(f"\nResults saved to: {OUTPUT_DIR.resolve()}")
    print("\nBaseline experiment finished successfully!")


if __name__ == "__main__":
    main()
