"""Safely add a Prediction Explorer tab to the existing ML Results page.

Run from the repository root. Does not modify other dashboards or any results.
"""

from pathlib import Path

PAGE = Path("pages/02_ML_Results.py")
IMPORT_ANCHOR = "from microtubule_simulator.results_display import"
IMPORT = "from microtubule_simulator.prediction_explorer_ui import render_prediction_explorer\n"
OLD_TABS = 't1, t2, t3 = st.tabs(["Confusion & per-class", "Training details", "Test predictions"])'
NEW_TABS = (
    't1, t2, t3, t4 = st.tabs([\n'
    '    "Confusion & per-class", "Training details", "Test predictions", "Prediction Explorer",\n'
    '])'
)
APPEND = "\nwith t4:\n    render_prediction_explorer(ROOT)\n"


def patch(source: str) -> str:
    """Be idempotent, and refuse unrecognized page layouts."""
    if IMPORT in source and "with t4:\n    render_prediction_explorer(ROOT)" in source:
        return source
    if source.count(IMPORT_ANCHOR) != 1 or source.count(OLD_TABS) != 1:
        raise ValueError("Unexpected ML Results page layout; no changes were made")
    if "with t4:" in source or IMPORT in source:
        raise ValueError("Partial Prediction Explorer integration found; no changes were made")
    source = source.replace(IMPORT_ANCHOR, IMPORT + IMPORT_ANCHOR, 1)
    source = source.replace(OLD_TABS, NEW_TABS, 1)
    source = source.rstrip() + "\n" + APPEND
    compile(source, str(PAGE), "exec")
    return source


def main() -> None:
    original = PAGE.read_text(encoding="utf-8")
    updated = patch(original)
    if original == updated:
        print(f"ALREADY UPDATED: {PAGE}")
        return
    PAGE.write_text(updated, encoding="utf-8")
    print(f"UPDATED: {PAGE} (added Prediction Explorer tab)")
    print("All saved predictions and other dashboards are unchanged.")


if __name__ == "__main__":
    main()
