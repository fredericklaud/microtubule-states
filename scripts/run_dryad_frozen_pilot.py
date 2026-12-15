"""Five-trace exploratory Dryad inference with the existing frozen A/B classifiers.

Run from the repository root: python scripts/run_dryad_frozen_pilot.py
No retraining, reference-label invention, or mutation of saved model files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_cross_regime import neural_predict
from train_microtubule_models import (
    FEATURES,
    STATES,
    make_windows,
    observed_features,
    valid_endpoint_mask,
)

DRYAD = ROOT.parent / "data_dyrad" / "doi_10_5061_dryad_6djh9w16v__v20240527"
RESULTS = ROOT / "results" / "dryad_pilot" / "frozen_transfer"
MODEL_ROOT = ROOT / "results" / "microtubule_ml"
RF_ROOT = ROOT / "results" / "rf_two_regimes"

# Deliberately small, illustrative sample. Filenames are NOT ground-truth labels.
SELECTION = (("ADM___Pause", 1), ("5_Rescues", 2), ("Cat_-_Rupture", 2))
MODELS = ("svm", "rf", "cnn", "lstm")


def select_traces(root: Path) -> list[Path]:
    """Pick five deterministic recorded traces without reading the whole archive."""
    selected = []
    for pattern, count in SELECTION:
        matches = sorted(root.glob(f"*{pattern}*.csv"))
        if len(matches) < count:
            raise FileNotFoundError(f"Need {count} files matching {pattern} in {root}; found {len(matches)}")
        selected.extend(matches[:count])
    if len(set(selected)) != 5:
        raise ValueError("Selection contained duplicate paths")
    return selected


def resample_trace(raw: pd.DataFrame, trace_id: str, *, offset_um: float = 0.5) -> pd.DataFrame:
    """0.6-second *completed-bin* medians, yielding a 0.01-minute sample grid.

    An offset is required because Dryad reports relative tip position, not an
    absolute microtubule length. The offset is an assumption, not a measurement.
    """
    required = {"timewave", "sR", "sFi"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Dryad CSV missing {required - set(raw.columns)}")
    frame = raw.loc[:, ["timewave", "sR", "sFi"]].replace([np.inf, -np.inf], np.nan).dropna()
    frame = frame.sort_values("timewave", kind="stable").drop_duplicates("timewave")
    if len(frame) < 100 or (frame["timewave"].diff().dropna() <= 0).any():
        raise ValueError("Invalid/too-short experimental time series")
    time = frame["timewave"].to_numpy()
    interval = np.median(np.diff(time))
    if not 0.004 <= interval <= 0.006:
        raise ValueError(f"Unexpected Dryad sampling interval {interval:.6g}s")
    # Values from the current completed 0.6s bin are available at its endpoint.
    bins = np.floor((time - time[0]) / 0.6 + 1e-9).astype(int)
    frame = frame.assign(bin_id=bins)
    agg = frame.groupby("bin_id", sort=True).agg(sR=("sR", "median"), force_pN=("sFi", "median"))
    # Exclude a final partial bin; avoid gaps that would distort velocity/features.
    counts = frame.groupby("bin_id", sort=True).size()
    agg = agg.loc[counts >= 100].copy()
    if len(agg) < 16 or not np.array_equal(agg.index.to_numpy(), np.arange(len(agg))):
        raise ValueError(f"At least 16 consecutive completed bins required: {trace_id}")
    delta_um = (agg["sR"].to_numpy() - agg["sR"].iloc[0]) / 1000.0
    out = pd.DataFrame({
        "trajectory_id": trace_id,
        "time_min": np.arange(len(agg), dtype=float) * 0.01,
        "length_um_observed": offset_um + delta_um,
        "displacement_um": delta_um,
        "force_pN": agg["force_pN"].to_numpy(),
    })
    return out


def prepare_records(dryad_root: Path, offset_um: float) -> tuple[pd.DataFrame, list[dict]]:
    parts, provenance = [], []
    for index, path in enumerate(select_traces(dryad_root), start=1):
        trace_id = f"dryad_{index:02d}"
        raw = pd.read_csv(path, usecols=["timewave", "sR", "sFi"])
        prepared = resample_trace(raw, trace_id, offset_um=offset_um)
        parts.append(prepared)
        provenance.append({
            "trace_id": trace_id, "source_file": path.name,
            "original_samples": len(raw), "resampled_bins": len(prepared),
            "min_force_pN": round(float(prepared.force_pN.min()), 4),
            "median_force_pN": round(float(prepared.force_pN.median()), 4),
            "duration_min": round(float(prepared.time_min.iloc[-1]), 4),
        })
    return pd.concat(parts, ignore_index=True), provenance


def map_rf_classes(predicted: np.ndarray) -> np.ndarray:
    """Refuse to infer what unlabeled numeric RF class IDs mean."""
    values = np.asarray(predicted)
    if not set(values.astype(str)).issubset(set(STATES)):
        raise ValueError("RF prediction labels are not explicit state strings; cannot safely map them")
    return values.astype(str)


def predict_models(frame: pd.DataFrame, model_root: Path, rf_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Support original trainer versions whose CNN forward references module-level torch.
    import torch
    import train_microtubule_models as training_module

    training_module.__dict__.setdefault("torch", torch)
    mask = valid_endpoint_mask(frame, window=16)
    rows = frame.loc[mask, ["trajectory_id", "time_min", "displacement_um", "force_pN"]].copy()
    raw_features = observed_features(frame).to_numpy(np.float32)
    diagnostics = []
    for regime in ("A", "B"):
        for model in MODELS:
            if model == "rf":
                # Import the project's OWN RF feature engineering (rolling 5-sample window).
                from microtubule_rfml import FEATURE_COLUMNS, extract_features

                path = rf_root / f"regime_{regime}" / "model.joblib"
                if not path.exists():
                    raise FileNotFoundError(f"Missing frozen RF model: {path}")
                if "state" in FEATURE_COLUMNS:
                    raise ValueError("RF features must not include true state labels")

                rf_input = frame.copy()
                rf_input["state"] = "growing"  # Placeholder, not ground truth.
                features = extract_features(rf_input, window=5)

                # Confirm that the placeholder cannot influence RF features.
                alternative = extract_features(
                    rf_input.assign(state="shortening"), window=5
                )
                if not features[FEATURE_COLUMNS].equals(
                    alternative[FEATURE_COLUMNS]
                ):
                    raise ValueError("RF features depend on invented labels")

                if not set(FEATURE_COLUMNS).issubset(features.columns):
                    raise ValueError(f"RF features missing: {set(FEATURE_COLUMNS) - set(features.columns)}")
                # Align RF features to the exact SVM/CNN/LSTM prediction rows.
                matched = rows[["trajectory_id", "time_min"]].merge(
                    features[["trajectory_id", "time_min", *FEATURE_COLUMNS]],
                    on=["trajectory_id", "time_min"],
                    how="left",
                    sort=False,
                    validate="one_to_one",
                    indicator=True,
                )
                if (matched["_merge"] != "both").any():
                    raise ValueError("RF features missing for prediction rows")
                x = matched[FEATURE_COLUMNS]
                if not np.isfinite(x.to_numpy(dtype=float)).all():
                    raise ValueError("Non-finite RF features after alignment")
                estimator = joblib.load(path)  # Locally trained, trusted checkpoint only.
                prediction = map_rf_classes(estimator.predict(x))
                del features
            else:
                folder = model_root / f"regime_{regime}" / model
                model_path = folder / ("model.joblib" if model == "svm" else "model.pt")
                scaler_path = folder / "scaler.joblib"
                metrics_path = folder / "metrics.json"
                for path in (model_path, scaler_path, metrics_path):
                    if not path.exists():
                        raise FileNotFoundError(f"Missing original frozen artifact: {path}")
                metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
                if metadata.get("model") != model or metadata.get("regime") != regime:
                    raise ValueError(f"Incorrect source checkpoint provenance: {model}/{regime}")
                if metadata.get("features") != list(FEATURES) or metadata.get("window_samples") != 16:
                    raise ValueError("Model feature/window contract mismatch")
                scaler = joblib.load(scaler_path)  # Original source-fitted scaler; never refit.
                if getattr(scaler, "n_features_in_", None) != len(FEATURES):
                    raise ValueError("Unexpected original scaler dimensions")
                z = scaler.transform(raw_features).astype(np.float32)
                diagnostics.append({
                    "source": regime, "model": model,
                    "fraction_abs_z_over_5": round(float((np.abs(z[mask]) > 5).any(axis=1).mean()), 4),
                    "maximum_abs_z": round(float(np.abs(z[mask]).max()), 3),
                })
                x = z[mask] if model == "svm" else make_windows(z, frame, 16)
                if model == "svm":
                    prediction_idx = joblib.load(model_path).predict(x)
                else:
                    prediction_idx = neural_predict(model_path, model, x, 16, "cpu", 256)
                prediction_idx = np.asarray(prediction_idx)
                if not np.isin(prediction_idx, range(len(STATES))).all():
                    raise ValueError("Unexpected classifier output classes")
                prediction = np.asarray(STATES)[prediction_idx.astype(int)]
            if len(prediction) != len(rows):
                raise ValueError(f"Prediction/row mismatch for {model}/{regime}")
            rows[f"{model}_{regime}"] = prediction
            print(f"PASS {model.upper()} trained on {regime}: {len(prediction)} predictions")
    for regime in ("A", "B"):
        columns = [f"{model}_{regime}" for model in MODELS]
        rows[f"all_agree_{regime}"] = rows[columns].nunique(axis=1).eq(1)
    return rows, pd.DataFrame(diagnostics)


def render_figures(rows: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    colors = {"growing": "#319665", "paused": "#d79d3d", "shortening": "#bc4771"}
    for trace_id, sample in rows.groupby("trajectory_id", sort=False):
        fig, axes = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True, height_ratios=[2, 1, 1])
        axes[0].plot(sample.time_min, sample.displacement_um, lw=1.4)
        axes[0].set_ylabel("Tip displacement (µm)")
        for i, regime in enumerate(("A", "B"), start=1):
            for j, model in enumerate(MODELS):
                col = f"{model}_{regime}"
                axes[i].scatter(sample.time_min, np.full(len(sample), j),
                                c=sample[col].map(colors), marker="s", s=13, linewidths=0)
            axes[i].set_yticks(range(len(MODELS)), [m.upper() for m in MODELS])
            axes[i].set_ylabel(f"Trained {regime}")
            axes[i].set_ylim(-0.6, len(MODELS) - 0.4)
        axes[-1].set_xlabel("Experimental time (min)")
        axes[0].set_title(f"{trace_id}: frozen synthetic-trained predictions (unverified)")
        fig.tight_layout()
        fig.savefig(output / f"{trace_id}.png", dpi=160)
        plt.close(fig)


def run(*, dryad_root: Path, model_root: Path, rf_root: Path, output: Path, offset_um: float) -> None:
    if not dryad_root.is_dir():
        raise FileNotFoundError(f"Dryad directory not found: {dryad_root}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output already populated: {output}; pass --overwrite to rerun")
    frame, provenance = prepare_records(dryad_root, offset_um)
    predictions, diagnostics = predict_models(frame, model_root, rf_root)
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "frozen_predictions.csv", index=False)
    diagnostics.to_csv(output / "feature_shift.csv", index=False)
    pd.DataFrame(provenance).to_csv(output / "trace_inventory.csv", index=False)
    render_figures(predictions, output / "figures")
    manifest = {
        "type": "exploratory_frozen_synthetic_to_real_predictions",
        "dryad_doi": "10.5061/dryad.6djh9w16v",
        "reference_labels_available": False,
        "accuracy_or_f1_computed": False,
        "selected_trace_count": len(provenance),
        "resample_interval_seconds": 0.6,
        "resample_method": "median of completed 0.6-second bins",
        "input_representation": "relative tip displacement plus assumed anchor",
        "assumed_initial_length_um": offset_um,
        "caution": (
            "Dryad tip position is not measured absolute microtubule length; force, noise, "
            "and time scales differ from synthetic training. Predictions are unvalidated."
        ),
        "traces": provenance,
    }
    (output / "pilot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for regime in ("A", "B"):
        print(f"Agreement among four classifiers trained on {regime}: "
              f"{predictions[f'all_agree_{regime}'].mean():.1%} (not accuracy)")
    print("Feature shift (fraction of predicted rows with |z| > 5):")
    print(diagnostics.to_string(index=False))
    print(f"Saved pilot results: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dryad-root", type=Path, default=DRYAD)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--rf-root", type=Path, default=RF_ROOT)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--offset-um", type=float, default=0.5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.offset_um):
        parser.error("--offset-um must be finite")
    if args.overwrite and args.output.exists():
        # Never delete output silently; target only files this script owns.
        for name in ("frozen_predictions.csv", "feature_shift.csv", "trace_inventory.csv", "pilot_manifest.json"):
            (args.output / name).unlink(missing_ok=True)
        for path in (args.output / "figures").glob("dryad_*.png") if (args.output / "figures").is_dir() else ():
            path.unlink()
    run(dryad_root=args.dryad_root, model_root=args.model_root, rf_root=args.rf_root,
        output=args.output, offset_um=args.offset_um)


if __name__ == "__main__":
    main()
