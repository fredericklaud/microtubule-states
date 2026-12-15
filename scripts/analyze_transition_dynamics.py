"""Analyze trajectory-level errors and dynamic-state transitions without retraining.

Run from the repository root::

    python scripts/analyze_transition_dynamics.py --replicates 2000 --seed 602

Reads the same 16 frozen model evaluations as analyze_microtubule_models.py.
Only held-out, warm-up-trimmed prediction rows are used.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_microtubule_models import (
    CONDITIONS,
    MODELS,
    ROOT,
    STATES,
    check_same_rows,
    load_condition,
    source_paths,
    standardize_predictions,
)

EVENT_TYPES = tuple(f"{a}_to_{b}" for a in STATES for b in STATES if a != b)
EVENT_CATEGORIES = ("all_exact", "any_change", "catastrophe", "rescue", *EVENT_TYPES)


def confusion_matrix(true: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Counts in fixed growing, paused, shortening order."""
    lookup = {name: i for i, name in enumerate(STATES)}
    counts = np.zeros((3, 3), dtype=np.int64)
    for actual, guess in zip(true, predicted, strict=True):
        counts[lookup[actual], lookup[guess]] += 1
    return counts


def balanced_accuracy_mcc(confusions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized balanced accuracy and multiclass MCC for (..., 3, 3) counts.

    Balanced accuracy averages recall over classes present among true labels.
    Undefined/degenerate MCC is set to zero, as in scikit-learn.
    """
    cm = np.asarray(confusions, dtype=float)
    diagonal = np.diagonal(cm, axis1=-2, axis2=-1)
    support = cm.sum(axis=-1)
    prediction_counts = cm.sum(axis=-2)
    recall = np.divide(diagonal, support, out=np.zeros_like(diagonal), where=support > 0)
    present = np.count_nonzero(support > 0, axis=-1)
    balanced = np.divide(
        recall.sum(axis=-1), present, out=np.full_like(present, np.nan, dtype=float),
        where=present > 0,
    )
    total = cm.sum(axis=(-1, -2))
    numerator = diagonal.sum(axis=-1) * total - (support * prediction_counts).sum(axis=-1)
    denominator = np.sqrt(
        np.maximum(total**2 - (support**2).sum(axis=-1), 0.0)
        * np.maximum(total**2 - (prediction_counts**2).sum(axis=-1), 0.0)
    )
    mcc = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return balanced, mcc


def change_positions(labels: np.ndarray) -> np.ndarray:
    """A transition at position k uses rows k-1 and k; row zero is left-censored."""
    return np.flatnonzero(labels[1:] != labels[:-1]) + 1


def near_transition_mask(true: np.ndarray, window: int) -> np.ndarray:
    if window < 0:
        raise ValueError("near-transition window must be nonnegative")
    near = np.zeros(len(true), dtype=bool)
    for location in change_positions(true):
        near[max(0, location - window):min(len(true), location + window + 1)] = True
    return near


def extract_events(frame: pd.DataFrame, label_column: str) -> list[tuple[int, float, str]]:
    """Return (sample index, time minutes, FROM_to_TO) from a single trajectory."""
    labels = frame[label_column].to_numpy()
    time = frame["time_min"].to_numpy(dtype=float)
    return [
        (int(i), float(time[i]), f"{labels[i-1]}_to_{labels[i]}")
        for i in change_positions(labels)
    ]


def event_matches(
    truth: list[tuple[int, float, str]],
    predictions: list[tuple[int, float, str]],
    tolerance: int,
    category: str,
) -> tuple[int, int, int, list[float]]:
    """One-to-one closest-index matching, within tolerance, inside a single trajectory.

    For all_exact, types must match. For any_change, type is ignored. For
    catastrophe, both growing/paused -> shortening count as the event family.
    Rescue is strictly shortening -> growing. A row at the first retained
    observation is never considered an observed transition.
    """
    if tolerance < 0:
        raise ValueError("event matching tolerance must be nonnegative")
    if category not in EVENT_CATEGORIES:
        raise ValueError(f"Unknown event category: {category}")

    def member(event: tuple[int, float, str]) -> bool:
        kind = event[2]
        if category in {"all_exact", "any_change"}:
            return True
        if category == "catastrophe":
            return kind in {"growing_to_shortening", "paused_to_shortening"}
        if category == "rescue":
            return kind == "shortening_to_growing"
        return kind == category

    selected_true = [e for e in truth if member(e)]
    selected_pred = [e for e in predictions if member(e)]
    candidates = []
    for i, t in enumerate(selected_true):
        for j, p in enumerate(selected_pred):
            distance = abs(t[0] - p[0])
            typed = category == "all_exact" or category in EVENT_TYPES
            if distance <= tolerance and (not typed or t[2] == p[2]):
                candidates.append((distance, i, j))
    candidates.sort()
    matched_true: set[int] = set()
    matched_pred: set[int] = set()
    delays_sec: list[float] = []
    for _, i, j in candidates:
        if i in matched_true or j in matched_pred:
            continue
        matched_true.add(i)
        matched_pred.add(j)
        delays_sec.append((selected_pred[j][1] - selected_true[i][1]) * 60)
    tp = len(matched_true)
    return tp, len(selected_pred) - tp, len(selected_true) - tp, delays_sec


def safe_ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def event_scores(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Undefined event scores are NaN (especially with no true events)."""
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    f1 = safe_ratio(2 * tp, 2 * tp + fp + fn) if tp + fn else float("nan")
    return {"precision": precision, "recall": recall, "f1": f1}


def per_trajectory_records(
    frame: pd.DataFrame, source: str, target: str, model: str,
    near_window: int, tolerance: int,
) -> tuple[list[dict], list[dict], dict]:
    trajectory_rows: list[dict] = []
    event_rows: list[dict] = []
    totals: dict[str, dict] = defaultdict(lambda: {
        "tp": 0, "fp": 0, "fn": 0, "delays_sec": [],
    })
    for trajectory_id, sub in frame.groupby("trajectory_id", sort=True):
        sub = sub.sort_values("time_min", kind="stable")
        true = sub["true_state"].to_numpy()
        pred = sub["predicted_state"].to_numpy()
        cm = confusion_matrix(true, pred)
        ba, mcc = balanced_accuracy_mcc(cm)
        near = near_transition_mask(true, near_window)
        incorrect = true != pred
        n_near = int(near.sum())
        n_far = len(sub) - n_near
        miss_near = int((incorrect & near).sum())
        miss_far = int((incorrect & ~near).sum())
        trajectory_rows.append({
            "source": source, "target": target, "model": model,
            "trajectory_id": trajectory_id, "n_observations": len(sub),
            "n_true_transitions": len(change_positions(true)),
            "balanced_accuracy": float(ba), "mcc": float(mcc),
            "accuracy": float(np.trace(cm) / cm.sum()),
            "near_observations": n_near, "near_errors": miss_near,
            "near_error_rate": safe_ratio(miss_near, n_near),
            "far_observations": n_far, "far_errors": miss_far,
            "far_error_rate": safe_ratio(miss_far, n_far),
        })
        true_events = extract_events(sub, "true_state")
        pred_events = extract_events(sub, "predicted_state")
        for category in EVENT_CATEGORIES:
            tp, fp, fn, delays = event_matches(true_events, pred_events, tolerance, category)
            total = totals[category]
            total["tp"] += tp
            total["fp"] += fp
            total["fn"] += fn
            total["delays_sec"].extend(delays)
            if category in {"all_exact", "catastrophe", "rescue"}:
                event_rows.append({
                    "source": source, "target": target, "model": model,
                    "trajectory_id": trajectory_id, "category": category,
                    "tp": tp, "fp": fp, "fn": fn,
                    "n_true_events": tp + fn,
                    "n_predicted_events": tp + fp,
                })
    return trajectory_rows, event_rows, totals


def aggregate_rows(
    source: str, target: str, model: str, trajectory_rows: list[dict],
    event_totals: dict[str, dict],
) -> tuple[dict, list[dict]]:
    near_count = sum(r["near_observations"] for r in trajectory_rows)
    far_count = sum(r["far_observations"] for r in trajectory_rows)
    near_missed = sum(r["near_errors"] for r in trajectory_rows)
    far_missed = sum(r["far_errors"] for r in trajectory_rows)
    near_rate = safe_ratio(near_missed, near_count)
    far_rate = safe_ratio(far_missed, far_count)
    neighborhood = {
        "source": source, "target": target, "model": model,
        "n_trajectories": len(trajectory_rows),
        "n_true_transitions": sum(r["n_true_transitions"] for r in trajectory_rows),
        "near_observations": near_count, "near_errors": near_missed,
        "near_error_rate": near_rate,
        "far_observations": far_count, "far_errors": far_missed,
        "far_error_rate": far_rate,
        "near_minus_far_error_rate": near_rate - far_rate,
    }
    event_summary = []
    for category in EVENT_CATEGORIES:
        total = event_totals[category]
        tp, fp, fn = total["tp"], total["fp"], total["fn"]
        delays = total["delays_sec"]
        event_summary.append({
            "source": source, "target": target, "model": model,
            "category": category, "tp": tp, "fp": fp, "fn": fn,
            "n_true_events": tp + fn, "n_predicted_events": tp + fp,
            **event_scores(tp, fp, fn),
            "mean_signed_detection_delay_sec": float(np.mean(delays)) if delays else np.nan,
            "mean_absolute_detection_delay_sec": float(np.mean(np.abs(delays))) if delays else np.nan,
        })
    return neighborhood, event_summary


def percentile_ci(samples: np.ndarray) -> tuple[float, float]:
    return tuple(float(x) for x in np.nanpercentile(samples, [2.5, 97.5]))


def condition_confidence_intervals(
    counts: np.ndarray, n_replicates: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample complete trajectories, jointly for all 4 models."""
    if n_replicates < 100:
        raise ValueError("At least 100 bootstrap replicates are required")
    if counts.shape[0] != len(MODELS) or counts.shape[1] < 2 or counts.shape[-2:] != (3, 3):
        raise ValueError("Expected (4 models, >=2 trajectories, 3 classes, 3 classes)")
    generator = np.random.default_rng(seed)
    samples = generator.integers(0, counts.shape[1], size=(n_replicates, counts.shape[1]))
    return balanced_accuracy_mcc(counts[:, samples].sum(axis=2))


def write_plot(
    frame: pd.DataFrame, field: str, filename: Path, title: str,
    ylabel: str, *, ylim: tuple[float, float] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    positions = np.arange(len(MODELS))
    width = 0.19
    for k, (source, target) in enumerate(CONDITIONS):
        part = frame[(frame.source == source) & (frame.target == target)].set_index("model")
        ys = [float(part.loc[m, field]) for m in MODELS]
        ax.bar(positions + (k - 1.5) * width, ys, width, label=f"{source}→{target}")
    ax.set_xticks(positions, [m.upper() for m in MODELS])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename.with_suffix(".png"), dpi=190)
    fig.savefig(filename.with_suffix(".pdf"))
    plt.close(fig)


def write_summary(
    classification: pd.DataFrame, neighborhoods: pd.DataFrame,
    events: pd.DataFrame, path: Path, tolerance: int, near_window: int,
) -> None:
    lines = [
        "# Additional microtubule classification and transition analysis", "",
        ("Calculated from the **same frozen, held-out prediction rows** used in the "
         "four-model comparison. No retraining or new data selection."), "",
        "## Balanced accuracy and multiclass MCC", "",
        "| Source → target | Model | Balanced accuracy (95% CI) | MCC (95% CI) |",
        "|---|---|---|---|",
    ]
    for row in classification.itertuples(index=False):
        lines.append(
            f"| {row.source}→{row.target} | {row.model.upper()} | "
            f"{row.balanced_accuracy:.4f} [{row.balanced_accuracy_ci_low:.4f}, "
            f"{row.balanced_accuracy_ci_high:.4f}] | "
            f"{row.mcc:.4f} [{row.mcc_ci_low:.4f}, {row.mcc_ci_high:.4f}] |"
        )
    lines.extend([
        "", "## Classification errors near true state transitions", "",
        (f"Near means ±{near_window} **retained samples** around a reference-state change; "
         "overlapping regions are counted once."), "",
        "| Source → target | Model | Near error | Far error | Near − far | True transitions |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in neighborhoods.itertuples(index=False):
        lines.append(
            f"| {row.source}→{row.target} | {row.model.upper()} | "
            f"{row.near_error_rate:.3f} | {row.far_error_rate:.3f} | "
            f"{row.near_minus_far_error_rate:+.3f} | {row.n_true_transitions} |"
        )
    lines.extend([
        "", "## Exact transition-event detection", "",
        (f"Events are matched one-to-one within ±{tolerance} retained samples; "
         "both the source and destination class must match. "
         "The first retained observation cannot be scored as an event."), "",
        "| Source → target | Model | Event precision | Event recall | Event F1 | TP / FP / FN |",
        "|---|---|---:|---:|---:|---|",
    ])
    for row in events[events.category == "all_exact"].itertuples(index=False):
        lines.append(
            f"| {row.source}→{row.target} | {row.model.upper()} | "
            f"{row.precision:.3f} | {row.recall:.3f} | {row.f1:.3f} | "
            f"{row.tp} / {row.fp} / {row.fn} |"
        )
    lines.extend([
        "", "### Interpretation restrictions", "",
        "- This is a **secondary diagnostic analysis** on the existing simulated test sets.",
        ("- Transition events are inferred from *state-label changes*, not measured "
         "  separately from microscopy or verified using simulator-internal events."),
        ("- Rare transitions (especially rescue) may have insufficient support; "
         "  missing/undefined scores are reported as NA, never interpreted as perfect."),
        ("- The first 15 trajectory observations were excluded in the main evaluation. "
         "  Transitions crossing this boundary cannot be assessed here."),
        ("- Model-predicted label flicker can generate extra transitions and lower "
         "  event precision despite strong observation-level macro-F1."),
        ("- Balanced accuracy and MCC CIs resample the same 30 complete test "
         "  trajectories; they do not establish experimental generalization."),
        ("- Hyperparameters and event tolerances were not selected to optimize "
         "  held-out event scores. All results are exploratory and uncorrected "
         "  for multiple comparisons."),
        "", "Outputs in this folder are ready for scientific reporting.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(
    root: Path, output: Path, n_replicates: int = 2000, seed: int = 602,
    tolerance: int = 2, near_window: int = 3,
) -> None:
    if tolerance < 0 or near_window < 0:
        raise ValueError("Sample windows cannot be negative")
    if n_replicates < 100:
        raise ValueError("At least 100 bootstrap replicates are required")
    classifications, trajectories, neighborhoods, events, event_by_traj = [], [], [], [], []
    provenance: dict[str, dict] = {}
    for condition_index, (source, target) in enumerate(CONDITIONS):
        counts, n_observations, n_trajectories, hashes = load_condition(root, source, target)
        if n_trajectories != 30:
            raise ValueError("Expected 30 held-out test trajectories per regime")
        boot_ba, boot_mcc = condition_confidence_intervals(
            counts, n_replicates, seed + condition_index
        )
        point_ba, point_mcc = balanced_accuracy_mcc(counts.sum(axis=1))
        reference = None
        for i, model in enumerate(MODELS):
            pred_path, _ = source_paths(root, source, target, model)
            pred_frame = standardize_predictions(pred_path)
            if reference is None:
                reference = pred_frame
            else:
                check_same_rows(reference, pred_frame)
            if len(pred_frame) != n_observations:
                raise ValueError("Mismatch with verified sample count")
            ba_lo, ba_hi = percentile_ci(boot_ba[i])
            mcc_lo, mcc_hi = percentile_ci(boot_mcc[i])
            classifications.append({
                "source": source, "target": target, "model": model,
                "balanced_accuracy": float(point_ba[i]),
                "balanced_accuracy_ci_low": ba_lo, "balanced_accuracy_ci_high": ba_hi,
                "mcc": float(point_mcc[i]), "mcc_ci_low": mcc_lo, "mcc_ci_high": mcc_hi,
                "n_trajectories": n_trajectories, "n_observations": n_observations,
            })
            per_traj, per_events, totals = per_trajectory_records(
                pred_frame, source, target, model, near_window, tolerance
            )
            trajectories.extend(per_traj)
            event_by_traj.extend(per_events)
            neighborhood, event_summary = aggregate_rows(source, target, model, per_traj, totals)
            neighborhoods.append(neighborhood)
            events.extend(event_summary)
        provenance[f"{source}_to_{target}"] = hashes

    output.mkdir(parents=True, exist_ok=True)
    classification = pd.DataFrame(classifications)
    trajectory = pd.DataFrame(trajectories)
    neighborhood = pd.DataFrame(neighborhoods)
    event = pd.DataFrame(events)
    pd.DataFrame(event_by_traj).to_csv(output / "event_by_trajectory.csv", index=False)
    classification.to_csv(output / "classification_additions.csv", index=False)
    trajectory.to_csv(output / "trajectory_metrics.csv", index=False)
    neighborhood.to_csv(output / "transition_neighborhoods.csv", index=False)
    event.to_csv(output / "transition_events.csv", index=False)
    write_summary(classification, neighborhood, event, output / "report_summary.md", tolerance, near_window)
    manifest = {
        "schema_version": 1,
        "evaluation": "frozen_prediction_transition_diagnostics",
        "seed": seed,
        "replicates": n_replicates,
        "tolerance_samples": tolerance,
        "near_window_samples": near_window,
        "event_definition": "state-label changes within the retained test time series",
        "event_matching": "nearest one-to-one within tolerance; exact from/to for all_exact",
        "first_retained_sample_is_left_censored": True,
        "state_order": list(STATES), "models": list(MODELS),
        "data_sha256": provenance,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_plot(classification, "balanced_accuracy", output / "figures" / "balanced_accuracy",
               "Balanced accuracy on held-out trajectories", "Balanced accuracy", ylim=(0, 1.03))
    write_plot(classification, "mcc", output / "figures" / "mcc",
               "Multiclass Matthews correlation coefficient", "MCC", ylim=(-0.05, 1.03))
    write_plot(neighborhood, "near_minus_far_error_rate", output / "figures" / "transition_error_gap",
               "Excess classification error near state changes", "Near error rate − far error rate")
    overall_events = event[event.category == "all_exact"]
    write_plot(overall_events, "f1", output / "figures" / "event_f1",
               "Exact transition-event F1 (± sample tolerance)", "Event F1", ylim=(0, 1.03))
    print(f"PASS: {len(classification)} matched evaluations, {len(trajectory)} trajectories-model records")
    print(f"PASS: {n_replicates:,} whole-trajectory resamples per condition")
    print(f"Transition matching: ±{tolerance} samples; neighborhood: ±{near_window} samples")
    view = classification[["source", "target", "model", "balanced_accuracy", "mcc"]].merge(
        overall_events[["source", "target", "model", "f1", "n_true_events"]],
        on=["source", "target", "model"], validate="one_to_one",
    )
    print(view.to_string(index=False, float_format=lambda number: f"{number:.4f}"))
    print(f"Saved: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results" / "microtubule_analysis" / "enhancements",
    )
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=602)
    parser.add_argument("--event-tolerance-samples", type=int, default=2)
    parser.add_argument("--near-window-samples", type=int, default=3)
    args = parser.parse_args()
    run(args.root.resolve(), args.output.resolve(), args.replicates, args.seed,
        args.event_tolerance_samples, args.near_window_samples)


if __name__ == "__main__":
    main()
