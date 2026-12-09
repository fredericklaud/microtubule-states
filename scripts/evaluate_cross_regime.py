"""Evaluate frozen microtubule classifiers on the opposite regime's held-out test.

No training, scaler fitting, checkpoint modification, or target-regime tuning.
Examples:
    python scripts/evaluate_cross_regime.py --model all --source both
    python scripts/evaluate_cross_regime.py --model cnn --source A
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from train_microtubule_models import (
    FEATURES,
    ROOT,
    STATES,
    build_neural_model,
    evaluate,
    labels,
    load_splits,
    make_windows,
    observed_features,
    valid_endpoint_mask,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_run(source: str, target: str, model: str, source_metrics: dict,
              source_manifest: dict, target_manifest: dict) -> int:
    """Reject mismatched artifacts, feature contracts, and overlapping trajectory splits."""
    if source == target:
        raise ValueError("Source and target regimes must differ")
    if source_metrics.get("model") != model or source_metrics.get("regime") != source:
        raise ValueError("Saved model metadata does not match requested source/model")
    if source_metrics.get("dataset_source_sha256") != source_manifest["export_sha256"]["all"]:
        raise ValueError("Source model was trained on a different dataset version")
    if source_metrics.get("features") != list(FEATURES):
        raise ValueError("Source model feature contract differs from evaluator")
    if source_metrics.get("states") != list(STATES):
        raise ValueError("Source model class order differs from evaluator")
    if source_metrics.get("split_seed") != source_manifest["split_seed"]:
        raise ValueError("Source model split seed differs from source manifest")
    if source_manifest["base_seed"] != target_manifest["base_seed"]:
        raise ValueError("Source/target trajectories do not use the same base seed")
    for split in ("train", "validation", "test"):
        left = set(source_manifest["split_counts"][split]["trajectory_ids"])
        right = set(target_manifest["split_counts"][split]["trajectory_ids"])
        if left != right:
            raise ValueError(f"Source/target {split} trajectory membership differs")
    train_or_val = (
        set(source_manifest["split_counts"]["train"]["trajectory_ids"])
        | set(source_manifest["split_counts"]["validation"]["trajectory_ids"])
    )
    target_test = set(target_manifest["split_counts"]["test"]["trajectory_ids"])
    if train_or_val & target_test:
        raise ValueError("Leakage: target test trajectories overlap source training/validation")
    window = source_metrics.get("window_samples")
    if not isinstance(window, int) or window < 2:
        raise ValueError("Invalid temporal window recorded in source metrics")
    return window


def target_inputs(frame: pd.DataFrame, scaler, model: str, window: int):
    """Apply the unchanged source scaler to causal target measurements."""
    mask = valid_endpoint_mask(frame, window)
    if not mask.any():
        raise ValueError("No eligible target test observations")
    raw = observed_features(frame).to_numpy(dtype=np.float32)
    if getattr(scaler, "n_features_in_", None) != len(FEATURES):
        raise ValueError("Source scaler has unexpected number of input features")
    scaled = scaler.transform(raw).astype(np.float32)
    x = scaled[mask] if model == "svm" else make_windows(scaled, frame, window)
    y = labels(frame, mask)
    if len(x) != len(y):
        raise ValueError("Target feature/label alignment mismatch")
    return x, y, mask


def neural_predict(model_path: Path, model_name: str, x: np.ndarray,
                   window: int, device: str, batch_size: int) -> np.ndarray:
    import torch

    if device == "auto":
        device = (
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available() else "cpu"
        )
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if checkpoint.get("model") != model_name:
        raise ValueError("Neural checkpoint has a different model architecture")
    if checkpoint.get("window") != window or tuple(checkpoint.get("features", ())) != FEATURES:
        raise ValueError("Neural checkpoint temporal/feature contract mismatch")
    network = build_neural_model(model_name, len(FEATURES), window)
    network.load_state_dict(checkpoint["state_dict"], strict=True)
    network = network.to(device).eval()
    batches = []
    with torch.inference_mode():
        for first in range(0, len(x), batch_size):
            tensor = torch.from_numpy(x[first:first + batch_size]).to(device)
            batches.append(network(tensor).argmax(dim=1).cpu().numpy())
    return np.concatenate(batches)


def evaluate_one(*, source: str, model: str, data_root: Path, result_root: Path,
                 device: str = "auto", batch_size: int = 256,
                 overwrite: bool = False) -> dict:
    target = "B" if source == "A" else "A"
    source_folder = result_root / f"regime_{source}" / model
    metrics_path = source_folder / "metrics.json"
    checkpoint_path = source_folder / ("model.joblib" if model == "svm" else "model.pt")
    scaler_path = source_folder / "scaler.joblib"
    for path in (metrics_path, checkpoint_path, scaler_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required source artifact missing: {path}")

    output_dir = result_root / "cross_regime" / f"{source}_to_{target}" / model
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"Cross-regime results already exist: {output_dir}; use --overwrite deliberately")

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    # Both split sets and their SHA-256 digests are verified before inference.
    source_frames, source_manifest = load_splits(source, data_root)
    target_frames, target_manifest = load_splits(target, data_root)
    del source_frames  # Never use source samples in this evaluation.
    window = check_run(source, target, model, saved, source_manifest, target_manifest)

    # These are locally trained artifacts, not externally supplied arbitrary models.
    scaler = joblib.load(scaler_path)
    frame = target_frames["test"]
    x, y, mask = target_inputs(frame, scaler, model, window)
    if model == "svm":
        classifier = joblib.load(checkpoint_path)
        prediction = classifier.predict(x)
    else:
        prediction = neural_predict(checkpoint_path, model, x, window, device, batch_size)
    prediction = np.asarray(prediction, dtype=np.int64)
    if prediction.shape != y.shape or not np.isin(prediction, range(len(STATES))).all():
        raise ValueError("Model returned invalid predictions")

    report = {
        "schema_version": 1,
        "evaluation": "frozen_cross_regime",
        "source_regime": source,
        "target_regime": target,
        "model": model,
        "states": list(STATES),
        "features": list(FEATURES),
        "window_samples": window,
        "source_training_dataset_sha256": saved["dataset_source_sha256"],
        "target_dataset_sha256": target_manifest["export_sha256"]["all"],
        "source_model_sha256": sha256_file(checkpoint_path),
        "source_scaler_sha256": sha256_file(scaler_path),
        "source_model_validation_macro_f1": saved["validation"]["macro_f1"],
        "source_model_test_macro_f1": saved["test"]["macro_f1"],
        "target_test_trajectories": len(target_manifest["split_counts"]["test"]["trajectory_ids"]),
        "target_test_observations": len(y),
        "test": evaluate(y, prediction),
    }
    rows = frame.loc[mask, ["trajectory_id", "time_min"]].copy()
    rows["true_state"] = np.asarray(STATES)[y]
    rows["predicted_state"] = np.asarray(STATES)[prediction]
    output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output_dir / "test_predictions.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"PASS {source} -> {target} / {model.upper()}: "
          f"macro-F1={report['test']['macro_f1']:.4f}, "
          f"accuracy={report['test']['accuracy']:.4f}, "
          f"samples={len(y):,} | {output_dir}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("A", "B", "both"), default="both")
    parser.add_argument("--model", choices=("svm", "cnn", "lstm", "all"), default="all")
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets" / "literature_guided_200")
    parser.add_argument("--result-root", type=Path, default=ROOT / "results" / "microtubule_ml")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    for source in (("A", "B") if args.source == "both" else (args.source,)):
        for model in (("svm", "cnn", "lstm") if args.model == "all" else (args.model,)):
            evaluate_one(source=source, model=model, data_root=args.data_root,
                         result_root=args.result_root, device=args.device,
                         batch_size=args.batch_size, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
