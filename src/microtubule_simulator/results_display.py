"""Normalize the two result formats for display without changing saved metrics."""

STATE_ORDER = ("growing", "paused", "shortening")


def states_for(metrics: dict) -> list[str]:
    """Return the fixed state order recorded in model results, if available."""
    return list(metrics.get("states", STATE_ORDER))


def count_test_observations(metrics: dict) -> int:
    """Read observation counts from either neural/SVM or RF result schemas."""
    if "target_test_observations" in metrics:
        return int(metrics["target_test_observations"])
    if "n_test_samples" in metrics:
        return int(metrics["n_test_samples"])
    if "test" in metrics.get("sample_counts", {}):
        return int(metrics["sample_counts"]["test"])
    return sum(sum(row) for row in metrics["test"]["confusion_matrix"])


def report_rows(metrics: dict) -> list[dict]:
    """Build matching per-class rows for existing and new Random Forest files."""
    test = metrics["test"]
    states = states_for(metrics)
    matrix = test["confusion_matrix"]
    rows = []
    for index, state in enumerate(states):
        if "classification_report" in test:
            raw = test["classification_report"][state]
        else:
            raw = test["per_state"][state]
        rows.append(
            {
                "State": state,
                "precision": raw["precision"],
                "recall": raw["recall"],
                "f1-score": raw["f1-score"],
                "support": raw.get("support", sum(matrix[index])),
            }
        )
    return rows
