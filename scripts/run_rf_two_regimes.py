"""Evaluate Random Forest separately across two microtubule regimes."""

import json
from pathlib import Path

import joblib
import pandas as pd

from microtubule_rfml import (
    FEATURE_COLUMNS,
    STATE_ORDER,
    evaluate_model,
    extract_features,
    train_random_forest,
)

DATA_ROOT = Path("datasets/literature_guided_200")
RESULT_ROOT = Path("results/rf_two_regimes")


def load_split(regime, split):
    folder = DATA_ROOT / f"regime_{regime}"
    manifest = json.loads((folder / "manifest.json").read_text())
    raw = pd.read_csv(folder / f"{split}.csv")
    raw = raw.sort_values(["trajectory_id", "time_min"]).copy()

    expected_ids = set(
        manifest["split_counts"][split]["trajectory_ids"]
    )
    assert set(raw["trajectory_id"]) == expected_ids

    raw["_sample_position"] = (
        raw.groupby("trajectory_id").cumcount()
    )

    features = extract_features(raw, window=5)

    # Match the 16-sample evaluation windows used by SVM/CNN/LSTM.
    features = features.loc[
        features["_sample_position"] >= 15
    ].drop(columns="_sample_position")

    expected_rows = len(raw) - 15 * raw["trajectory_id"].nunique()
    assert len(features) == expected_rows

    return features.reset_index(drop=True)


def summarize(metrics):
    return {
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["f1_macro"]),
        "per_state": {
            state: {
                key: float(metrics["classification_report"][state][key])
                for key in ("precision", "recall", "f1-score")
            }
            for state in STATE_ORDER
        },
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
    }


def save_evaluation(folder, model, data, name):
    folder.mkdir(parents=True, exist_ok=True)

    metrics = summarize(evaluate_model(model, data))

    (folder / "metrics.json").write_text(
        json.dumps(
            {
                "experiment": name,
                "model": "random_forest",
                "features": FEATURE_COLUMNS,
                "excluded_initial_samples_per_trajectory": 15,
                "n_test_samples": len(data),
                "test": metrics,
            },
            indent=2,
        )
    )

    predictions = data[
        ["trajectory_id", "time_min", "state"]
    ].copy()

    predictions["predicted_state"] = model.predict(
        data[FEATURE_COLUMNS]
    )
    predictions.to_csv(folder / "test_predictions.csv", index=False)

    print(
        f"{name}: accuracy={metrics['accuracy']:.4f}, "
        f"macro-F1={metrics['macro_f1']:.4f}, "
        f"rows={len(data)}"
    )


def main():
    models = {}
    test_sets = {}

    for regime in ("A", "B"):
        train = load_split(regime, "train")
        validation = load_split(regime, "validation")
        test = load_split(regime, "test")

        model = train_random_forest(
            train,
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            random_state=602,
        )

        folder = RESULT_ROOT / f"regime_{regime}"
        folder.mkdir(parents=True, exist_ok=True)

        joblib.dump(model, folder / "model.joblib", compress=3)

        val = summarize(evaluate_model(model, validation))
        print(f"Regime {regime} validation macro-F1: {val['macro_f1']:.4f}")

        save_evaluation(folder, model, test, f"RF {regime} -> {regime}")

        models[regime] = model
        test_sets[regime] = test

    for source, target in (("A", "B"), ("B", "A")):
        save_evaluation(
            RESULT_ROOT / f"transfer_{source}_to_{target}",
            models[source],
            test_sets[target],
            f"RF {source} -> {target}",
        )


if __name__ == "__main__":
    main()
