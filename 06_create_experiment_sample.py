
from pathlib import Path
import random
import pandas as pd

# ============================================================
# APTOS 2019 - FIXED EXPERIMENT SAMPLE
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = Path(
    r"C:\Users\COMPU MART\.cache\kagglehub\datasets\mariaherrerot\aptos2019\versions\3"
)

RESULTS_DIR = PROJECT_DIR / "Image_Processing" / "results"
OUTPUT_DIR = RESULTS_DIR / "experiments" / "sample"

SEED = 42
TRAIN_PER_CLASS = 10
VALIDATION_PER_CLASS = 2

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train": {
        "csv": "train_1.csv",
        "processed": RESULTS_DIR / "processed" / "train" / "resized",
        "count": TRAIN_PER_CLASS,
    },
    "validation": {
        "csv": "valid.csv",
        "processed": RESULTS_DIR / "processed" / "validation" / "resized",
        "count": VALIDATION_PER_CLASS,
    },
}

random.seed(SEED)

all_samples = []

for split_name, config in SPLITS.items():

    print(f"\n--- {split_name.upper()} ---")

    csv_path = DATASET_DIR / config["csv"]
    processed_dir = config["processed"]

    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    if not processed_dir.is_dir():
        raise FileNotFoundError(processed_dir)

    df = pd.read_csv(csv_path)

    required = {"id_code", "diagnosis"}

    if not required.issubset(df.columns):
        raise ValueError(f"Invalid CSV columns: {csv_path}")

    df["id_code"] = df["id_code"].astype(str).str.strip()

    if df["id_code"].duplicated().any():
        raise ValueError(f"Duplicate IDs in {split_name}")

    split_samples = []

    for diagnosis in range(5):

        class_df = df[df["diagnosis"] == diagnosis]

        available = []

        for _, row in class_df.iterrows():

            image_id = row["id_code"]
            image_path = processed_dir / f"{image_id}.png"

            if image_path.is_file():
                available.append({
                    "image_id": image_id,
                    "diagnosis": diagnosis,
                    "split": split_name,
                    "image_path": str(image_path),
                })

        required_count = config["count"]

        if len(available) < required_count:
            raise ValueError(
                f"Not enough images for class {diagnosis} "
                f"in {split_name}: {len(available)}"
            )

        selected = random.sample(available, required_count)

        split_samples.extend(selected)

        print(
            f"Class {diagnosis}: "
            f"{len(selected)} images selected"
        )

    all_samples.extend(split_samples)

result = pd.DataFrame(all_samples)

result = result.sort_values(
    ["split", "diagnosis", "image_id"]
).reset_index(drop=True)

output_csv = OUTPUT_DIR / "experiment_sample.csv"

result.to_csv(
    output_csv,
    index=False,
    encoding="utf-8-sig"
)

summary = (
    result.groupby(["split", "diagnosis"])
    .size()
    .unstack(fill_value=0)
)

print("\n" + "=" * 55)
print("FIXED EXPERIMENT SAMPLE COMPLETED")
print("=" * 55)

print("\nSample summary:")
print(summary)

print("\nTotal images:", len(result))
print("Unique IDs:", result["image_id"].nunique())
print("CSV:", output_csv)

assert result["image_id"].nunique() == len(result)
assert len(result) == 60
assert set(result["diagnosis"]) == set(range(5))

print("\nVALIDATION: PASSED")
