"""Final four-model comparison with paired trajectory-bootstrap uncertainty.

Reads existing prediction/metric CSV/JSON files. Does not train or load models.
Usage: python scripts/analyze_microtubule_models.py --replicates 2000
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("svm", "rf", "cnn", "lstm")
STATES = ("growing", "paused", "shortening")
CONDITIONS = (("A", "A"), ("B", "B"), ("A", "B"), ("B", "A"))
PAIRS = (("cnn", "rf"), ("lstm", "rf"), ("cnn", "lstm"), ("rf", "svm"))


def source_paths(root: Path, source: str, target: str, model: str) -> tuple[Path, Path]:
    if model == "rf":
        folder = (
            root / "results" / "rf_two_regimes" / f"regime_{source}"
            if source == target
            else root / "results" / "rf_two_regimes" / f"transfer_{source}_to_{target}"
        )
    else:
        folder = (
            root / "results" / "microtubule_ml" / f"regime_{source}" / model
            if source == target
            else root / "results" / "microtubule_ml" / "cross_regime"
            / f"{source}_to_{target}" / model
        )
    return folder / "test_predictions.csv", folder / "metrics.json"


def standardize_predictions(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    if "true_state" not in frame and "state" in frame:
        frame = frame.rename(columns={"state": "true_state"})
    required = {"trajectory_id", "time_min", "true_state", "predicted_state"}
    if not required.issubset(frame):
        raise ValueError(f"{csv_path}: missing columns {sorted(required - set(frame))}")
    frame = frame[["trajectory_id", "time_min", "true_state", "predicted_state"]]
    if frame.isna().any().any():
        raise ValueError(f"{csv_path}: null values")
    if frame.duplicated(["trajectory_id", "time_min"]).any():
        raise ValueError(f"{csv_path}: duplicate trajectory/time positions")
    if not set(frame["true_state"]).issubset(STATES):
        raise ValueError(f"{csv_path}: invalid true labels")
    if not set(frame["predicted_state"]).issubset(STATES):
        raise ValueError(f"{csv_path}: invalid predicted labels")
    return frame.sort_values(["trajectory_id", "time_min"], kind="stable").reset_index(drop=True)


def check_same_rows(reference: pd.DataFrame, candidate: pd.DataFrame) -> None:
    if not reference[["trajectory_id", "time_min", "true_state"]].equals(
        candidate[["trajectory_id", "time_min", "true_state"]]
    ):
        raise ValueError("Models did not evaluate identical trajectory/time/label rows")


def confusion_by_trajectory(frame: pd.DataFrame, ids: list[str]) -> np.ndarray:
    state_to_i = {name: i for i, name in enumerate(STATES)}
    counts = np.zeros((len(ids), len(STATES), len(STATES)), dtype=np.int64)
    row_id = {tid: index for index, tid in enumerate(ids)}
    if set(frame["trajectory_id"]) != set(ids):
        raise ValueError("Test trajectory IDs differ from manifest")
    for tid, true, pred in frame[["trajectory_id", "true_state", "predicted_state"]].itertuples(
        index=False, name=None
    ):
        counts[row_id[tid], state_to_i[true], state_to_i[pred]] += 1
    return counts


def measures(confusions: np.ndarray) -> dict[str, np.ndarray]:
    """Return scores for any shape [..., 3, 3] confusion tensors."""
    confusions = np.asarray(confusions, dtype=np.float64)
    diagonal = np.diagonal(confusions, axis1=-2, axis2=-1)
    actual = confusions.sum(axis=-1)
    predicted = confusions.sum(axis=-2)
    denominator = actual + predicted
    f1 = np.divide(
        2 * diagonal, denominator,
        out=np.zeros_like(diagonal), where=denominator > 0,
    )
    totals = confusions.sum(axis=(-1, -2))
    accuracy = np.divide(
        diagonal.sum(axis=-1), totals,
        out=np.zeros_like(totals), where=totals > 0,
    )
    paused_recall = np.divide(
        diagonal[..., 1], actual[..., 1],
        out=np.zeros_like(totals), where=actual[..., 1] > 0,
    )
    return {"macro_f1": f1.mean(axis=-1), "accuracy": accuracy, "paused_recall": paused_recall}


def paired_bootstrap(confusions: np.ndarray, n_replicates: int, seed: int) -> dict[str, np.ndarray]:
    """Sample complete trajectories once per replicate, shared by all models.

    confusions shape: (models, trajectories, 3, 3)
    Returns metric arrays of shape (models, replicates).
    """
    if confusions.ndim != 4 or confusions.shape[2:] != (3, 3):
        raise ValueError("Expected (models, trajectories, 3, 3)")
    if confusions.shape[1] < 2:
        raise ValueError("At least two independent trajectories are required")
    if n_replicates < 100:
        raise ValueError("At least 100 bootstrap replicates are required")
    draw = np.random.default_rng(seed).integers(
        0, confusions.shape[1], size=(n_replicates, confusions.shape[1])
    )
    return measures(confusions[:, draw].sum(axis=2))


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def load_condition(root: Path, source: str, target: str):
    manifest_path = root / "datasets" / "literature_guided_200" / f"regime_{target}" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    ids = sorted(manifest["split_counts"]["test"]["trajectory_ids"])
    expected = manifest["split_counts"]["test"]["samples"] - 15 * len(ids)
    if len(ids) != 30:
        raise ValueError(f"Expected 30 test trajectories; got {len(ids)}")
    per_model, hashes = [], {}
    reference = None
    for model in MODELS:
        predictions_path, metrics_path = source_paths(root, source, target, model)
        if not predictions_path.is_file() or not metrics_path.is_file():
            raise FileNotFoundError(
                f"Missing {source}->{target} {model} predictions or metrics: {predictions_path}, {metrics_path}"
            )
        predictions = standardize_predictions(predictions_path)
        if len(predictions) != expected:
            raise ValueError(f"{predictions_path}: expected {expected} rows, got {len(predictions)}")
        if reference is None:
            reference = predictions
        else:
            check_same_rows(reference, predictions)
        per_trajectory = confusion_by_trajectory(predictions, ids)
        metrics = json.loads(metrics_path.read_text())
        recorded_cm = np.asarray(metrics["test"]["confusion_matrix"])
        if not np.array_equal(recorded_cm, per_trajectory.sum(axis=0)):
            raise ValueError(f"{model}: saved confusion matrix differs from predictions")
        computed = measures(per_trajectory.sum(axis=0))
        for name in ("macro_f1", "accuracy"):
            if abs(float(computed[name]) - float(metrics["test"][name])) > 1e-6:
                raise ValueError(f"{model}: saved {name} differs from predictions")
        hashes[model] = {
            "predictions_sha256": digest(predictions_path),
            "metrics_sha256": digest(metrics_path),
        }
        per_model.append(per_trajectory)
    return np.stack(per_model), expected, len(ids), hashes


def chart(results: pd.DataFrame, source_target: list[tuple[str, str]], path: Path, title: str) -> None:
    subset = results[(results["metric"] == "macro_f1")].copy()
    model_names = [m.upper() for m in MODELS]
    positions = np.arange(len(MODELS))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8.3, 5.2))
    for offset_i, (source, target) in enumerate(source_target):
        part = subset[(subset.source == source) & (subset.target == target)].set_index("model")
        score = np.array([part.loc[m, "estimate"] for m in MODELS])
        lower = np.array([part.loc[m, "ci_low"] for m in MODELS])
        upper = np.array([part.loc[m, "ci_high"] for m in MODELS])
        pos = positions + (offset_i - 0.5) * width
        ax.bar(pos, score, width=width, label=f"{source} → {target}")
        ax.errorbar(pos, score, yerr=np.vstack((np.maximum(score - lower, 0), np.maximum(upper - score, 0))),
                    fmt="none", capsize=3, color="black", linewidth=1)
    ax.set_xticks(positions, model_names)
    ax.set_ylabel("Macro-F1")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.text(0.5, 0.01, "Error bars: percentile 95% CI, resampling 30 complete test trajectories",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def write_summary(summary: pd.DataFrame, differences: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Microtubule four-model evaluation: trajectory-level uncertainty",
        "",
        "All scores use the same held-out time points for each target regime.",
        "Each 95% percentile bootstrap interval resamples **30 complete test trajectories** ",
        "with replacement, preserving temporal dependence within trajectories. ",
        "Paired model differences use identical trajectory draws.",
        "",
        "## Test macro-F1 (95% trajectory-bootstrap CI)", "",
        "| Training → test | Model | Macro-F1 | 95% CI |",
        "|---|---|---:|---:|",
    ]
    subset = summary[summary["metric"] == "macro_f1"]
    for row in subset.itertuples(index=False):
        lines.append(
            f"| {row.source} → {row.target} | {row.model.upper()} | {row.estimate:.4f} | "
            f"[{row.ci_low:.4f}, {row.ci_high:.4f}] |"
        )
    lines += ["", "## Paired differences in macro-F1 (95% CI)", "",
              "| Training → test | Comparison | Difference | 95% CI |",
              "|---|---|---:|---:|"]
    for row in differences.itertuples(index=False):
        lines.append(
            f"| {row.source} → {row.target} | {row.model_left.upper()} − {row.model_right.upper()} "
            f"| {row.estimate:+.4f} | [{row.ci_low:+.4f}, {row.ci_high:+.4f}] |"
        )
    lines += [
        "", "## Interpretation limits", "",
        "- The 30 test trajectories are the resampling units, not individual time points.",
        ("- These intervals describe variation over the held-out simulated trajectory set; "
        "  they do not measure real-world biological generalization or training-seed uncertainty."),
        "- All regimes originate from one synthetic simulator with differing rescue rates.",
        ("- CNN/LSTM use 16-step inputs, whereas RF/SVM use current, engineered causal features; "
        "  any advantage cannot be assigned to architecture alone."),
        "- No multiple-testing correction is applied to exploratory paired comparisons.",
        "", "Outputs: `uncertainty_metrics.csv`, `paired_differences.csv`, and PNG/PDF figures.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(root: Path, output: Path, n_replicates: int, seed: int) -> None:
    rows, diff_rows, provenance = [], [], {}
    for condition_index, (source, target) in enumerate(CONDITIONS):
        confusions, n_samples, n_trajectories, hashes = load_condition(root, source, target)
        scores = measures(confusions.sum(axis=1))
        boot = paired_bootstrap(confusions, n_replicates, seed + condition_index)
        for i, model in enumerate(MODELS):
            for metric in ("macro_f1", "accuracy", "paused_recall"):
                low, high = percentile_interval(boot[metric][i])
                rows.append({"source": source, "target": target, "model": model,
                             "metric": metric, "estimate": float(scores[metric][i]),
                             "ci_low": low, "ci_high": high,
                             "n_trajectories": n_trajectories, "n_observations": n_samples})
        for left, right in PAIRS:
            il, ir = MODELS.index(left), MODELS.index(right)
            difference = boot["macro_f1"][il] - boot["macro_f1"][ir]
            low, high = percentile_interval(difference)
            diff_rows.append({"source": source, "target": target,
                              "model_left": left, "model_right": right,
                              "estimate": float(scores["macro_f1"][il] - scores["macro_f1"][ir]),
                              "ci_low": low, "ci_high": high})
        provenance[f"{source}_to_{target}"] = hashes
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    differences = pd.DataFrame(diff_rows)
    summary.to_csv(output / "uncertainty_metrics.csv", index=False)
    differences.to_csv(output / "paired_differences.csv", index=False)
    write_summary(summary, differences, output / "scientific_summary.md")
    (output / "analysis_manifest.json").write_text(
        json.dumps({"bootstrap": "paired trajectory percentile bootstrap", "seed": seed,
                    "replicates": n_replicates, "resampling_unit": "test trajectory",
                    "models": list(MODELS), "states": list(STATES),
                    "prediction_and_metric_hashes": provenance}, indent=2) + "\n"
    )
    chart(summary, [("A", "A"), ("B", "B")], output / "figures" / "within_regime_macro_f1",
          "Within-regime classification performance")
    chart(summary, [("A", "B"), ("B", "A")], output / "figures" / "cross_regime_macro_f1",
          "Cross-regime generalization")
    print("PASS: 16 evaluations matched source metrics; all four models used identical target rows")
    print(f"PASS: {n_replicates:,} paired whole-trajectory bootstrap replicates per condition")
    print(summary.loc[summary.metric == "macro_f1", ["source", "target", "model", "estimate", "ci_low", "ci_high"]].to_string(index=False, float_format=lambda n: f"{n:.4f}"))
    print(f"Saved: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "microtubule_analysis")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=602)
    args = parser.parse_args()
    run(args.root.resolve(), args.output.resolve(), args.replicates, args.seed)


if __name__ == "__main__":
    main()
