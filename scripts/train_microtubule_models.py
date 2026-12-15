"""Train leakage-safe SVM / CNN / LSTM microtubule-state classifiers.

Usage: python scripts/train_microtubule_models.py --model svm --regime A
All models use the SAME observed-only, causal features and exact trajectory splits.
CNN/LSTM use trailing 16-sample windows, while SVM uses the five current features.
For fair evaluation, all models score the same rows (drop initial 15 per trajectory).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import StandardScaler

STATES = ("growing", "paused", "shortening")
FEATURES = (
    "length_um_observed",
    "velocity_um_per_min",
    "previous_velocity_um_per_min",
    "rolling_mean_velocity_um_per_min",
    "rolling_std_velocity_um_per_min",
)
SPLITS = ("train", "validation", "test")
ROOT = Path(__file__).resolve().parents[1]


def load_splits(regime: str, data_root: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    folder = data_root / f"regime_{regime}"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    frames = {}
    memberships = {}
    for split in SPLITS:
        split_file = folder / f"{split}.csv"
        digest = hashlib.sha256()
        with split_file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != manifest["export_sha256"][split]:
            raise ValueError(f"{split}: CSV SHA-256 differs from manifest")
        df = pd.read_csv(split_file)
        required = {"trajectory_id", "time_min", "length_um_observed", "state"}
        if not required.issubset(df.columns):
            raise ValueError(f"{split}: missing required columns {required - set(df.columns)}")
        if df[list(required - {"trajectory_id", "state"})].isna().any().any():
            raise ValueError(f"{split}: missing measurements")
        if not set(df["state"].unique()).issubset(set(STATES)):
            raise ValueError(f"{split}: unexpected state label")
        df = df.sort_values(["trajectory_id", "time_min"], kind="stable").reset_index(drop=True)
        if df.duplicated(["trajectory_id", "time_min"]).any():
            raise ValueError(f"{split}: duplicate trajectory/time")
        expected_ids = set(manifest["split_counts"][split]["trajectory_ids"])
        actual_ids = set(df["trajectory_id"])
        if actual_ids != expected_ids:
            raise ValueError(f"{split}: trajectory IDs differ from manifest")
        if len(df) != manifest["split_counts"][split]["samples"]:
            raise ValueError(f"{split}: row count differs from manifest")
        frames[split] = df
        memberships[split] = actual_ids
    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1:]:
            if memberships[first] & memberships[second]:
                raise ValueError(f"Leakage: shared trajectory IDs between {first} and {second}")
    return frames, manifest


def observed_features(df: pd.DataFrame) -> pd.DataFrame:
    """All features depend on the current or past observed length, never future rows."""
    group = df.groupby("trajectory_id", sort=False)
    dt = group["time_min"].diff()
    velocity = (group["length_um_observed"].diff() / dt).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    velocity.name = "velocity_um_per_min"
    prev = velocity.groupby(df["trajectory_id"], sort=False).shift(1).fillna(0.0)
    rolling_mean = velocity.groupby(df["trajectory_id"], sort=False).transform(
        lambda v: v.rolling(window=5, min_periods=1).mean()
    )
    rolling_std = velocity.groupby(df["trajectory_id"], sort=False).transform(
        lambda v: v.rolling(window=5, min_periods=1).std(ddof=0)
    )
    out = pd.DataFrame({
        "length_um_observed": df["length_um_observed"].to_numpy(),
        "velocity_um_per_min": velocity.to_numpy(),
        "previous_velocity_um_per_min": prev.to_numpy(),
        "rolling_mean_velocity_um_per_min": rolling_mean.to_numpy(),
        "rolling_std_velocity_um_per_min": rolling_std.to_numpy(),
    })
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Non-finite derived features")
    return out


def valid_endpoint_mask(df: pd.DataFrame, window: int) -> np.ndarray:
    return df.groupby("trajectory_id", sort=False).cumcount().to_numpy() >= window - 1


def make_windows(features: np.ndarray, df: pd.DataFrame, window: int) -> np.ndarray:
    """Trailing windows never cross trajectory boundaries."""
    parts = []
    for indices in df.groupby("trajectory_id", sort=False).indices.values():
        trajectory = features[indices]
        if len(trajectory) < window:
            continue
        # NumPy returns (samples, features, window) when sliding along axis zero.
        views = np.lib.stride_tricks.sliding_window_view(trajectory, window, axis=0)
        parts.append(views.transpose(0, 2, 1).copy())
    if not parts:
        raise ValueError("No valid windows; reduce --window")
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    indices = list(range(len(STATES)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=indices, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=indices).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=indices, target_names=STATES,
            output_dict=True, zero_division=0,
        ),
    }


def labels(df: pd.DataFrame, mask: np.ndarray) -> np.ndarray:
    return pd.Categorical(df.loc[mask, "state"], categories=STATES).codes.astype(np.int64)


def build_neural_model(model_name: str, n_features: int, window: int):
    import torch
    from torch import nn

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(n_features, 32, kernel_size=5, padding=2), nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            )
            self.head = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 3))

        def forward(self, x):
            h = self.net(x.transpose(1, 2))
            return self.head(torch.cat([h[:, :, -1], h.mean(dim=2)], dim=1))

    class LSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=n_features, hidden_size=48, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(48, 3))

        def forward(self, x):
            _, (hidden, _) = self.lstm(x)
            return self.head(hidden[-1])

    return CNN() if model_name == "cnn" else LSTM()


def train_svm(train_x, train_y, val_x, val_y, test_x, test_y, folder: Path):
    import joblib
    from sklearn.svm import LinearSVC

    history = []
    best_model, best_score, best_c = None, -1.0, None
    for c in (0.1, 1.0):
        model = LinearSVC(C=c, class_weight="balanced", max_iter=5000, dual=False, random_state=602)
        model.fit(train_x, train_y)
        metrics = evaluate(val_y, model.predict(val_x))
        history.append({"C": c, "validation_accuracy": metrics["accuracy"], "validation_macro_f1": metrics["macro_f1"]})
        if metrics["macro_f1"] > best_score:
            best_model, best_score, best_c = model, metrics["macro_f1"], c
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    val_pred, test_pred = best_model.predict(val_x), best_model.predict(test_x)
    # Save scaler separately in main; never load this file from the Streamlit page.
    joblib.dump(best_model, folder / "model.joblib")
    return val_pred, test_pred, {"SVM_kernel": "linear", "C": best_c, "class_weight": "balanced"}


def train_neural(model_name, datasets, val_y, test_y, folder, *, seed, epochs, batch_size, learning_rate, device):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    target_device = torch.device(device)

    train_x, train_y = datasets["train"]
    val_x, _ = datasets["validation"]
    test_x, _ = datasets["test"]
    model = build_neural_model(model_name, train_x.shape[2], train_x.shape[1]).to(target_device)
    counts = np.bincount(train_y, minlength=3)
    class_weights = len(train_y) / (len(STATES) * np.maximum(counts, 1))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=target_device))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )

    def predict(x):
        model.eval()
        scores = []
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                tensor = torch.from_numpy(x[start:start + batch_size]).to(target_device)
                scores.append(model(tensor).argmax(dim=1).cpu().numpy())
        return np.concatenate(scores)

    history = []
    best_f1, best_state, best_epoch, stale = -1.0, None, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        weighted_train_loss, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(target_device), y.to(target_device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            weighted_train_loss += float(loss.item()) * len(y)
            n += len(y)
        preds = predict(val_x)
        val_metrics = evaluate(val_y, preds)
        row = {
            "epoch": epoch, "train_loss": weighted_train_loss / n,
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        print(f"  epoch {epoch:02d} | loss={row['train_loss']:.4f} | val macro-F1={row['validation_macro_f1']:.4f}", flush=True)
        if row["validation_macro_f1"] > best_f1 + 1e-5:
            best_f1, best_epoch, stale = row["validation_macro_f1"], epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= 4:
            break

    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    if best_state is None:
        raise RuntimeError("Training produced no checkpoints")
    model.load_state_dict(best_state)
    torch.save({"model": model_name, "state_dict": best_state, "window": train_x.shape[1], "features": FEATURES}, folder / "model.pt")
    return predict(val_x), predict(test_x), {
        "optimizer": "Adam", "learning_rate": learning_rate, "batch_size": batch_size,
        "epochs_requested": epochs, "epochs_completed": len(history), "best_epoch": best_epoch,
        "device": device, "class_weight": "inverse_frequency",
    }


def train_one(args, regime):
    data_root = Path(args.data_root).resolve()
    result_root = Path(args.result_root).resolve()
    folder = result_root / f"regime_{regime}" / args.model
    if (folder / "metrics.json").exists() and not args.overwrite:
        raise FileExistsError(f"Results already exist: {folder}. Use --overwrite intentionally.")
    folder.mkdir(parents=True, exist_ok=True)
    frames, manifest = load_splits(regime, data_root)
    windows = {}
    masks = {name: valid_endpoint_mask(frame, args.window) for name, frame in frames.items()}
    raw = {name: observed_features(frame).to_numpy(np.float32) for name, frame in frames.items()}
    scaler = StandardScaler().fit(raw["train"][masks["train"]])
    xs = {name: scaler.transform(raw[name]).astype(np.float32) for name in SPLITS}
    ys = {name: labels(frames[name], masks[name]) for name in SPLITS}
    if any(len(y) == 0 for y in ys.values()):
        raise ValueError("At least one split has no eligible rows")

    start = time.monotonic()
    if args.model == "svm":
        chosen_xs = {name: xs[name][masks[name]] for name in SPLITS}
        val_pred, test_pred, hyperparameters = train_svm(
            chosen_xs["train"], ys["train"], chosen_xs["validation"], ys["validation"],
            chosen_xs["test"], ys["test"], folder,
        )
    else:
        windows = {name: make_windows(xs[name], frames[name], args.window) for name in SPLITS}
        for name in SPLITS:
            if len(windows[name]) != len(ys[name]):
                raise ValueError(f"{name}: window/label misalignment")
        datasets = {name: (windows[name], ys[name]) for name in SPLITS}
        val_pred, test_pred, hyperparameters = train_neural(
            args.model, datasets, ys["validation"], ys["test"], folder,
            seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate, device=args.device,
        )
    import joblib
    joblib.dump(scaler, folder / "scaler.joblib")
    elapsed = time.monotonic() - start
    test_rows = frames["test"].loc[masks["test"], ["trajectory_id", "time_min"]].copy()
    test_rows["true_state"] = np.asarray(STATES)[ys["test"]]
    test_rows["predicted_state"] = np.asarray(STATES)[test_pred]
    test_rows.to_csv(folder / "test_predictions.csv", index=False)

    def git_sha():
        try:
            return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    metrics = {
        "schema_version": 1,
        "model": args.model, "regime": regime, "states": list(STATES),
        "dataset_source_sha256": manifest["export_sha256"]["all"],
        "split_seed": manifest["split_seed"], "code_commit": git_sha(),
        "features": list(FEATURES), "window_samples": args.window,
        "sample_counts": {name: len(ys[name]) for name in SPLITS},
        "trajectory_counts": {name: len(manifest["split_counts"][name]["trajectory_ids"]) for name in SPLITS},
        "hyperparameters": hyperparameters,
        "runtime_seconds": round(elapsed, 3),
        "validation": evaluate(ys["validation"], val_pred),
        "test": evaluate(ys["test"], test_pred),
    }
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"PASS regime {regime} / {args.model}: val macro-F1={metrics['validation']['macro_f1']:.4f}, "
          f"test macro-F1={metrics['test']['macro_f1']:.4f} | {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("svm", "cnn", "lstm"))
    parser.add_argument("--regime", choices=("A", "B", "both"), default="both")
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets" / "literature_guided_200")
    parser.add_argument("--result-root", type=Path, default=ROOT / "results" / "microtubule_ml")
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--seed", type=int, default=602)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.window < 2:
        parser.error("--window must be at least 2")
    for regime in ("A", "B") if args.regime == "both" else (args.regime,):
        train_one(args, regime)


if __name__ == "__main__":
    main()
