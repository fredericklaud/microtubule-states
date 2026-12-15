"""Add Random Forest results to both existing Streamlit dashboards.

Run once from repository root. Refuses unexpected source layouts and writes no
files unless both pages can be patched successfully.
"""

from pathlib import Path

TRAIN = Path("pages/02_ML_Results.py")
CROSS = Path("pages/03_Cross_Regime.py")
MARKER = "from microtubule_simulator.results_display import"


def sub(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"{label}: expected one match, found {count}; nothing written")
    return source.replace(old, new, 1)


def patch_train(s: str) -> str:
    s = sub(
        s,
        "import streamlit as st\n",
        "import streamlit as st\n\n"
        "from microtubule_simulator.results_display import (\n"
        "    count_test_observations,\n    report_rows,\n    states_for,\n)\n",
        "training imports",
    )
    s = sub(
        s,
        'RESULTS = ROOT / "results" / "microtubule_ml"\n',
        'RESULTS = ROOT / "results" / "microtubule_ml"\n'
        'RF_RESULTS = ROOT / "results" / "rf_two_regimes"\n',
        "RF results directory",
    )
    s = sub(
        s,
        '''    for model in ("svm", "cnn", "lstm"):
        path = RESULTS / f"regime_{regime}" / model / "metrics.json"
        if path.is_file():
            runs[(regime, model)] = path
''',
        '''    for model in ("svm", "rf", "cnn", "lstm"):
        path = (
            RF_RESULTS / f"regime_{regime}" / "metrics.json"
            if model == "rf"
            else RESULTS / f"regime_{regime}" / model / "metrics.json"
        )
        if path.is_file():
            runs[(regime, model)] = path
''',
        "training model discovery",
    )
    s = sub(
        s,
        '''        "Test accuracy": m["test"]["accuracy"], "Val macro-F1": m["validation"]["macro_f1"],
        "Test samples": m["sample_counts"]["test"],
''',
        '''        "Test accuracy": m["test"]["accuracy"],
        "Val macro-F1": m.get("validation", {}).get("macro_f1"),
        "Test samples": count_test_observations(m),
''',
        "training summary rows",
    )
    s = sub(
        s,
        'st.dataframe(pd.DataFrame(summary_rows).sort_values(["Regime", "Model"]), hide_index=True, width="stretch")\n',
        'summary_df = pd.DataFrame(summary_rows).sort_values(["Regime", "Model"])\n'
        'st.dataframe(summary_df, hide_index=True, width="stretch")\n'
        'st.bar_chart(summary_df.pivot(index="Model", columns="Regime", values="Test macro-F1"))\n'
        'st.caption("RF has different engineered features and does not persist validation scores "\n'
        '           "in its two-regime metrics files.")\n',
        "training comparison chart",
    )
    s = sub(
        s,
        '''col3.metric("Val macro-F1", f"{m['validation']['macro_f1']:.3f}")
col4.metric("Test observations", f"{m['sample_counts']['test']:,}")
''',
        '''val_f1 = m.get("validation", {}).get("macro_f1")
col3.metric("Val macro-F1", f"{val_f1:.3f}" if val_f1 is not None else "Not saved")
col4.metric("Test observations", f"{count_test_observations(m):,}")
''',
        "training metric cards",
    )
    s = sub(s, '    states = m["states"]\n', '    states = states_for(m)\n', "training state names")
    s = sub(
        s,
        '''    report = m["test"]["classification_report"]
    st.dataframe(pd.DataFrame([{"State": name, **{metric: report[name][metric] for metric in ("precision", "recall", "f1-score", "support")}} for name in states]), hide_index=True, width="stretch")
''',
        '''    st.dataframe(pd.DataFrame(report_rows(m)), hide_index=True, width="stretch")
''',
        "training per-state report",
    )
    s = sub(
        s,
        '''    st.write(f"**Temporal window:** {m['window_samples']} observations (CNN/LSTM); SVM uses current causal features")
    st.write("**Training samples:**", m["sample_counts"]["train"])
    st.write("**Training runtime:**", f"{m['runtime_seconds']:.1f} seconds")
    st.json({"hyperparameters": m["hyperparameters"], "dataset_sha256": m["dataset_source_sha256"], "code_commit": m.get("code_commit")})
''',
        '''    if model == "rf":
        st.write("**Feature engineering:** 5-step backward-looking velocity statistics.")
        st.write("**Common evaluation window:** Excludes first 15 rows per trajectory.")
        st.caption("RF validation macro-F1, training runtime and full provenance "
                   "were not saved in the two-regime RF metrics file.")
        st.json({"experiment": m.get("experiment"), "features": m.get("features"),
                 "excluded_initial_samples_per_trajectory":
                 m.get("excluded_initial_samples_per_trajectory")})
    else:
        st.write(f"**Temporal window:** {m['window_samples']} observations "
                 "(CNN/LSTM); SVM uses current causal features")
        st.write("**Training samples:**", m["sample_counts"]["train"])
        st.write("**Training runtime:**", f"{m['runtime_seconds']:.1f} seconds")
        st.json({"hyperparameters": m["hyperparameters"],
                 "dataset_sha256": m["dataset_source_sha256"],
                 "code_commit": m.get("code_commit")})
''',
        "training details metadata",
    )
    s = sub(
        s,
        '''        mismatches = int((subset["true_state"] != subset["predicted_state"]).sum())
''',
        '''        truth_column = "true_state" if "true_state" in subset else "state"
        mismatches = int((subset[truth_column] != subset["predicted_state"]).sum())
''',
        "training prediction labels",
    )
    return s


def patch_cross(s: str) -> str:
    s = sub(
        s,
        "import streamlit as st\n",
        "import streamlit as st\n\n"
        "from microtubule_simulator.results_display import (\n"
        "    count_test_observations,\n    report_rows,\n    states_for,\n)\n",
        "cross imports",
    )
    s = sub(
        s,
        'st.caption("Frozen models and training-fitted scalers. Target-regime TEST trajectories only; no retraining or target tuning.")',
        'st.caption("Frozen models; training-fitted scalers where applicable. Target-regime TEST trajectories only; no retraining or target tuning.")',
        "cross page introduction",
    )
    s = sub(
        s,
        'RESULTS = ROOT / "results" / "microtubule_ml" / "cross_regime"\n',
        'RESULTS = ROOT / "results" / "microtubule_ml" / "cross_regime"\n'
        'RF_RESULTS = ROOT / "results" / "rf_two_regimes"\n\n'
        '''def source_test_f1(source: str, model: str, evaluation: dict) -> float | None:
    if model != "rf":
        return evaluation.get("source_model_test_macro_f1")
    path = RF_RESULTS / f"regime_{source}" / "metrics.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["test"]["macro_f1"]
''',
        "cross results directory",
    )
    s = sub(
        s,
        '''    for model in ("svm", "cnn", "lstm"):
        path = RESULTS / f"{source}_to_{target}" / model / "metrics.json"
        if path.is_file():
            runs[(source, target, model)] = path
''',
        '''    for model in ("svm", "rf", "cnn", "lstm"):
        path = (
            RF_RESULTS / f"transfer_{source}_to_{target}" / "metrics.json"
            if model == "rf"
            else RESULTS / f"{source}_to_{target}" / model / "metrics.json"
        )
        if path.is_file():
            runs[(source, target, model)] = path
''',
        "cross model discovery",
    )
    s = sub(
        s,
        '''        "Source test macro-F1": m["source_model_test_macro_f1"],
        "Target observations": m["target_test_observations"],
''',
        '''        "Source test macro-F1": source_test_f1(source, model, m),
        "Target observations": count_test_observations(m),
''',
        "cross table rows",
    )
    s = sub(
        s,
        'st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch")\n',
        'comparison_df = pd.DataFrame(records)\n'
        'st.dataframe(comparison_df, hide_index=True, width="stretch")\n'
        'st.bar_chart(comparison_df.pivot(index="Model", columns="Direction", values="Target test macro-F1"))\n',
        "cross comparison chart",
    )
    s = sub(
        s,
        '''c.metric("Source test macro-F1", f"{m['source_model_test_macro_f1']:.3f}")
''',
        '''source_f1 = source_test_f1(source, model, m)
c.metric("Source test macro-F1", f"{source_f1:.3f}" if source_f1 is not None else "Not saved")
''',
        "cross metric cards",
    )
    s = sub(
        s,
        '''        z=matrix, x=m["states"], y=m["states"], colorscale="Blues", text=matrix,
''',
        '''        z=matrix, x=states_for(m), y=states_for(m), colorscale="Blues", text=matrix,
''',
        "cross confusion state names",
    )
    s = sub(
        s,
        '''    report = m["test"]["classification_report"]
    rows = [{"State": label, **{
        name: report[label][name] for name in ("precision", "recall", "f1-score", "support")
    }} for label in m["states"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
''',
        '''    st.dataframe(pd.DataFrame(report_rows(m)), hide_index=True, width="stretch")
''',
        "cross per-state report",
    )
    s = sub(
        s,
        '''with st.expander("Evaluation provenance"):
    st.json({
        "source_model_sha256": m["source_model_sha256"],
        "source_scaler_sha256": m["source_scaler_sha256"],
        "source_dataset_sha256": m["source_training_dataset_sha256"],
        "target_dataset_sha256": m["target_dataset_sha256"],
        "temporal_window": m["window_samples"],
        "features": m["features"],
        "target_test_trajectories": m["target_test_trajectories"],
    })
''',
        '''with st.expander("Evaluation provenance"):
    if model == "rf":
        st.json({
            "experiment": m.get("experiment"),
            "features": m.get("features"),
            "excluded_initial_samples_per_trajectory":
                m.get("excluded_initial_samples_per_trajectory"),
            "source_model": str(RF_RESULTS / f"regime_{source}" / "model.joblib"),
            "note": "The RF runner did not persist hashes for source model or datasets; "
                    "no scaler is required for RF.",
        })
    else:
        st.json({
            "source_model_sha256": m["source_model_sha256"],
            "source_scaler_sha256": m["source_scaler_sha256"],
            "source_dataset_sha256": m["source_training_dataset_sha256"],
            "target_dataset_sha256": m["target_dataset_sha256"],
            "temporal_window": m["window_samples"],
            "features": m["features"],
            "target_test_trajectories": m["target_test_trajectories"],
        })
''',
        "cross provenance block",
    )
    return s


def main() -> None:
    originals = {path: path.read_text(encoding="utf-8") for path in (TRAIN, CROSS)}
    patched = {}
    for path, original in originals.items():
        if MARKER in original:
            print(f"ALREADY UPDATED: {path}")
            continue
        updated = (patch_train if path == TRAIN else patch_cross)(original)
        compile(updated, str(path), "exec")
        patched[path] = updated
    for path, updated in patched.items():
        path.write_text(updated, encoding="utf-8")
        print(f"UPDATED: {path}")
    print("Dashboard integration completed; existing result files unchanged.")


if __name__ == "__main__":
    main()
