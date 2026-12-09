from pathlib import Path

import pandas as pd

BASE_DIR = Path("datasets/literature_guided_200")
OUTPUT_DIR = BASE_DIR / "combined"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for split in ["train", "validation", "test"]:
    regime_frames = []

    for regime in ["regime_A", "regime_B"]:
        file_path = BASE_DIR / regime / f"{split}.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Missing dataset: {file_path}")

        df = pd.read_csv(file_path)

        # Keep trajectories from the two regimes separate.
        df["trajectory_id"] = regime + "_" + df["trajectory_id"].astype(str)

        regime_frames.append(df)

    combined = pd.concat(regime_frames, ignore_index=True)

    output_path = OUTPUT_DIR / f"microtubule_{split}.csv"
    combined.to_csv(output_path, index=False)

    print(f"\n{split.upper()}")
    print(f"Combined samples: {len(combined):,}")
    print(f"Unique trajectories: {combined['trajectory_id'].nunique():,}")
    print("State distribution:")
    print(combined["state"].value_counts().to_string())
    print(f"Saved: {output_path}")

print("\nCombined literature-guided datasets created successfully.")
