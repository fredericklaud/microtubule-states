"""Read-only presentation of exploratory Dryad predictions; no model loads."""

from pathlib import Path

import pandas as pd
import streamlit as st


def show_frozen_predictions(root: Path) -> None:
    folder = root / "results" / "dryad_pilot" / "frozen_transfer"
    path = folder / "frozen_predictions.csv"
    st.header("Frozen models on real Dryad recordings")
    st.caption("Exploratory synthetic-to-real predictions, NOT measured accuracy.")
    if not path.is_file():
        st.info("Run `python scripts/run_dryad_frozen_pilot.py` to generate frozen predictions.")
        return

    data = pd.read_csv(path)

    # Summary of all real-data predictions: model agreement is not accuracy.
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

    trace = st.selectbox("Experimental recording", sorted(data["trajectory_id"].unique()), key="dryad_trace")
    trained = st.radio("Models trained on synthetic regime", ["A", "B"], horizontal=True, key="dryad_regime")
    subset = data.loc[data["trajectory_id"] == trace].copy()
    columns = ["time_min", "displacement_um", "force_pN"] + [f"{model}_{trained}" for model in ("svm", "rf", "cnn", "lstm")]
    st.metric("All four models agree (not accuracy)", f"{subset[f'all_agree_{trained}'].mean():.1%}")
    image = folder / "figures" / f"{trace}.png"
    if image.exists():
        st.image(str(image), caption="Predictions from models trained on both synthetic regimes", width="stretch")
    st.dataframe(subset[columns], hide_index=True, width="stretch")
    st.download_button("Download this prediction table", subset[columns].to_csv(index=False),
                       file_name=f"dryad_{trace}_source_{trained}.csv", mime="text/csv")

    shift_path = folder / "feature_shift.csv"
    if shift_path.exists():
        with st.expander("Input distribution shift diagnostics"):
            st.dataframe(pd.read_csv(shift_path), hide_index=True, width="stretch")
            st.caption("Large standardized-feature deviations indicate the real data differ from synthetic training inputs.")
    st.warning(
        "Experimental tip displacement is not absolute microtubule length. An assumed starting "
        "length of 0.5 µm was used. Time-point ground-truth labels are unavailable, so these "
        "predictions cannot be scored for accuracy, recall, or F1."
    )
