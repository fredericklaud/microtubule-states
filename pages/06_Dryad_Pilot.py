"""Exploratory experimental microtubule dynamics from Dryad."""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
FIGURE = (
    ROOT
    / "results"
    / "dryad_pilot"
    / "experimental_position_velocity_force.png"
)

st.set_page_config(
    page_title="Experimental Data (Dryad)",
    page_icon="🔬",
    layout="wide",
)

st.title("Experimental Microtubule Dynamics")
st.caption(
    "Exploratory Dryad pilot: experimental tip displacement, "
    "velocity, and applied force."
)

st.markdown(
    "These measurements help us compare real microtubule movement "
    "with the synthetic trajectories used to train our classifiers."
)

st.subheader("Experimental recordings")

summary = pd.DataFrame(
    [
        {
            "Recording": "Pause-associated",
            "Duration (s)": 23.08,
            "Samples": 4617,
            "Median force (pN)": 0.94,
            "Observation": "Movement slows to near zero.",
        },
        {
            "Recording": "Rescue-associated",
            "Duration (s)": 41.95,
            "Samples": 8391,
            "Median force (pN)": 2.01,
            "Observation": "Rapid negative displacement near the end.",
        },
        {
            "Recording": "Catastrophe-associated",
            "Duration (s)": 458.45,
            "Samples": 91692,
            "Median force (pN)": 3.99,
            "Observation": "Mostly increasing displacement.",
        },
    ]
)

st.dataframe(summary, hide_index=True, width="stretch")

st.subheader("Position, velocity, and force")

if FIGURE.is_file():
    st.image(
        str(FIGURE),
        caption=(
            "Three experimental recordings. Velocity estimated "
            "over a 2-second interval."
        ),
        width="stretch",
    )
else:
    st.warning(
        "Plot not found. Generate "
        "results/dryad_pilot/experimental_position_velocity_force.png "
        "using the earlier analysis."
    )

st.subheader("Key observations")

st.markdown(
    """
- The pause-associated trace shows a clear reduction in movement.
- The rescue-associated trace contains a period of rapid negative displacement.
- The selected catastrophe-associated trace does not show an unmistakable catastrophe.
- Experimental recordings were sampled at approximately 200 Hz.
- The applied force differs across recordings.
"""
)

st.info(
    "This is an exploratory experimental-data comparison, not a "
    "validated synthetic-to-real classification experiment. "
    "The recordings do not provide verified growing/paused/shortening "
    "labels at every time point."
)

st.download_button(
    "Download recording summary",
    data=summary.to_csv(index=False),
    file_name="dryad_pilot_summary.csv",
    mime="text/csv",
)

st.caption(
    "Source: Dryad dataset, DOI 10.5061/dryad.6djh9w16v. "
    "Original experimental CSVs remain outside the project repository."
)

# Frozen Dryad prediction explorer (exploratory)
from microtubule_simulator.dryad_transfer_view import show_frozen_predictions

show_frozen_predictions(ROOT)
