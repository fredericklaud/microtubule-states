"""Main navigation for the Microtubule Dynamics Lab."""

from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent

PAGE_CONFIG = {
    "02_ML_Results": ("ML Results", "📊"),
    "03_Cross_Regime": ("Cross-Regime Evaluation", "🔄"),
    "04_Scientific_Analysis": ("Scientific Analysis", "📈"),
    "05_Transition_Insights": ("Transition Insights", "⚡"),
    "06_Dryad_Pilot": ("Experimental Data (Dryad)", "🔬"),
}

pages = [
    st.Page(
        str(ROOT / "streamlit_app.py"),
        title="Trajectory Simulator",
        icon="🧬",
        default=True,
    )
]

for path in sorted((ROOT / "pages").glob("*.py")):
    default_title = path.stem.split("_", 1)[-1].replace("_", " ")
    title, icon = PAGE_CONFIG.get(path.stem, (default_title, "📄"))

    pages.append(
        st.Page(
            str(path),
            title=title,
            icon=icon,
        )
    )

navigation = st.navigation(
    {"🔬 Microtubule Dynamics Lab": pages}
)

st.sidebar.caption(
    "Simulation · Classification · Scientific Analysis"
)

navigation.run()
