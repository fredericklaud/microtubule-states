"""Small presentation-only update to the existing Dryad Streamlit viewer."""
from pathlib import Path

path = Path("src/microtubule_simulator/dryad_transfer_view.py")
source = path.read_text(encoding="utf-8")
start_token = "    prediction_cols = [\n"
end_token = '    trace = st.selectbox("Experimental recording"'

if start_token not in source and 'st.subheader("What did the models predict?")' in source:
    print("PASS: Presentation improvements already installed; no changes made")
    raise SystemExit(0)
if source.count(start_token) != 1 or source.count(end_token) != 1:
    raise SystemExit("Expected Dryad viewer structure not found. No changes made.")

start = source.index(start_token)
end = source.index(end_token)
if end <= start:
    raise SystemExit("Unexpected viewer ordering. No changes made.")

addition = '''    # Summary of all real-data predictions: model agreement is not accuracy.
    models = ("svm", "rf", "cnn", "lstm")
    distributions = []
    for regime in ("A", "B"):
        for model in models:
            col = f"{model}_{regime}"
            if col not in data.columns:
                raise ValueError(f"Missing frozen prediction column: {col}")
            rates = data[col].value_counts(normalize=True)
            distributions.append({
                "Trained on": regime,
                "Model": model.upper(),
                "Growing (%)": 100 * rates.get("growing", 0),
                "Paused (%)": 100 * rates.get("paused", 0),
                "Shortening (%)": 100 * rates.get("shortening", 0),
            })

    distribution = pd.DataFrame(distributions)
    st.subheader("What did the models predict?")
    st.dataframe(distribution.round(2), hide_index=True, width="stretch")
    low = distribution["Paused (%)"].min()
    high = distribution["Paused (%)"].max()
    st.warning(
        f"Across the eight frozen model configurations, {low:.1f}%–{high:.1f}% "
        "of experimental observations were predicted as paused. "
        "High agreement is NOT experimental classification accuracy."
    )

    comparison_path = folder / "feature_distribution_comparison.csv"
    if comparison_path.is_file():
        comparison = pd.read_csv(comparison_path)
        st.subheader("Why might experimental predictions differ?")
        st.caption(
            "Experimental feature values compared with the synthetic "
            "training data's 5th–95th percentile ranges."
        )
        c1, c2, c3 = st.columns(3)
        diagnostic_features = (
            ("A", "rolling_std_velocity_um_per_min"),
            ("A", "length_um_observed"),
            ("B", "length_um_observed"),
        )
        descriptions = (
            "Velocity variability outside A range",
            "Length outside A range",
            "Length outside B range",
        )
        for widget, (regime, feature), description in zip(
            (c1, c2, c3), diagnostic_features, descriptions, strict=True
        ):
            match = comparison.loc[
                (comparison["trained_on"] == regime)
                & (comparison["feature"] == feature),
                "real_outside_synthetic_5th_95th_pct",
            ]
            if not match.empty:
                widget.metric(description, f"{match.iloc[0]:.1f}%")

        visible = [
            "trained_on", "feature", "synthetic_median", "real_median",
            "real_outside_synthetic_5th_95th_pct",
        ]
        st.dataframe(comparison[visible].round(2), hide_index=True, width="stretch")
        st.caption(
            "These comparisons are descriptive, not biological labels or accuracy "
            "estimates. Experimental tip displacement is not absolute length; "
            "the transfer pilot assumes an initial length of 0.5 µm."
        )
    else:
        st.info("Run `python scripts/compare_dryad_features.py` for the feature comparison.")

'''
updated = source[:start] + addition + source[end:]
path.write_text(updated, encoding="utf-8")
print("PASS: Dryad prediction distribution and feature comparison are now prominent")
