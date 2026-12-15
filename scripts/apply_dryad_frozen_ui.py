"""Idempotently append the real-data prediction viewer to the existing Dryad page."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "pages" / "06_Dryad_Pilot.py"
MARKER = "# Frozen Dryad prediction explorer (exploratory)"


def main() -> None:
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    if PAGE.exists():
        source = PAGE.read_text(encoding="utf-8")
    else:
        source = (
            '"""Dryad experimental pilot page."""\n'
            "from pathlib import Path\n"
            "import streamlit as st\n"
            "ROOT = Path(__file__).resolve().parents[1]\n"
            'st.set_page_config(page_title="Experimental Data (Dryad)", layout="wide")\n'
            'st.title("Experimental Microtubule Dynamics (Dryad)")\n'
        )
    if MARKER not in source:
        source = source.rstrip() + (
            "\n\n" + MARKER + "\n"
            "from microtubule_simulator.dryad_transfer_view import show_frozen_predictions\n"
            "show_frozen_predictions(ROOT)\n"
        )
        PAGE.write_text(source, encoding="utf-8")
    else:
        print("Dryad viewer already installed")

    nav = ROOT / "app.py"
    if nav.is_file():
        txt = nav.read_text(encoding="utf-8")
        entry = '    "06_Dryad_Pilot": ("Experimental Data (Dryad)", "🔬"),\n'
        if entry not in txt and '    "05_Transition_Insights": ("Transition Insights", "⚡"),\n' in txt:
            txt = txt.replace('    "05_Transition_Insights": ("Transition Insights", "⚡"),\n',
                              '    "05_Transition_Insights": ("Transition Insights", "⚡"),\n' + entry)
            nav.write_text(txt, encoding="utf-8")
    print("PASS: Dryad viewer available under pages/06_Dryad_Pilot.py")


if __name__ == "__main__":
    main()
