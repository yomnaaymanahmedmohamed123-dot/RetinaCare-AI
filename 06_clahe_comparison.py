
from pathlib import Path
import pandas as pd
import json

# ==================================================
# APTOS - REPRODUCIBLE EXPERIMENT SAMPLE
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = Path(
    r"C:\Users\COMPU MART\.cache\kagglehub\datasets\mariaherrerot\aptos2019\versions\3"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "Image_Processing"
    / "results"
    / "experiments"
    / "sample"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 50
RANDOM_SEED = 42

SPLITS = {
    "train": "train_1.csv",
    "validation": "valid.csv",
}

all_samples = []

for split, csv_name in SPLITS.items():

    csv_path = DATASET_DIR / csv_name

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)

    required = {"id_code", "diagnosis"}

    if not required.issubset(df.columns):
        raise ValueError(f"Invalid columns in {csv_name}")

    if df["id_code"].duplicated().any():
        raise ValueError(f"Duplicate IDs in {csv_name}")

    # Stratified sample across the five classes.
    samples = []

    for class_id in range(5):

        class_df = df[df["diagnosis"] == class_id]

        if class_df.empty:
            raise ValueError(
                f"Class {class_id} missing in {split}"
            )

        count = round(
            SAMPLE_SIZE * len(class_df) / len(df)
        )

        count = max(1, count)

        selected = class_df.sample(
            n=min(count, len(class_df)),
            random_state=RANDOM_SEED
        )

        samples.append(selected)

    sample_df = pd.concat(samples)

    sample_df = sample_df.drop_duplicates(
        subset="id_code"
    )

    sample_df = sample_df.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    sample_df["split"] = split

    all_samples.append(sample_df)

    print(f"\n{split.upper()}")
    print("Selected:", len(sample_df))
    print("Class distribution:")
    print(sample_df["diagnosis"].value_counts().sort_index())

result = pd.concat(
    all_samples,
    ignore_index=True
)

csv_output = OUTPUT_DIR / "experiment_sample.csv"

result.to_csv(
    csv_output,
    index=False
)

metadata = {
    "random_seed": RANDOM_SEED,
    "requested_sample_per_split": SAMPLE_SIZE,
    "actual_sample_count": len(result),
    "splits": {
        split: int(
            (result["split"] == split).sum()
        )
        for split in SPLITS
    },
    "classes": sorted(
        result["diagnosis"].unique().tolist()
    )
}

json_output = OUTPUT_DIR / "sample_metadata.json"

json_output.write_text(
    json.dumps(metadata, indent=4),
    encoding="utf-8"
)

print("\n" + "=" * 50)
print("EXPERIMENT SAMPLE CREATED")
print("=" * 50)
print("Total:", len(result))
print("CSV:", csv_output)
print("Metadata:", json_output)
