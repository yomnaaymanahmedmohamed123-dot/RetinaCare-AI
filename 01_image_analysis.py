
from pathlib import Path
import json
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError

# ==========================================
# 1. Paths and Configuration
# ==========================================

DATASET_ROOT = Path(
    r"C:\Users\COMPU MART\.cache\kagglehub\datasets\mariaherrerot\aptos2019\versions\3"
)

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train": ("train_images", "train_1.csv"),
    "validation": ("val_images", "valid.csv"),
    "test": ("test_images", "test.csv"),
}

CLASS_NAMES = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}

print("=" * 60)
print("APTOS 2019 - IMAGE ANALYSIS")
print("=" * 60)

# ==========================================
# 2. Verify Dataset
# ==========================================

if not DATASET_ROOT.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_ROOT}")

analysis = {
    "dataset": "APTOS 2019",
    "total_images": 0,
    "splits": {},
    "corrupted_images": [],
    "missing_images": {},
    "duplicate_image_ids": {},
}

all_dimensions = []
all_modes = Counter()
sample_images = {}

# ==========================================
# 3. Analyze Each Split
# ==========================================

for split_name, (folder_name, csv_name) in SPLITS.items():

    print(f"\n--- Analyzing {split_name.upper()} ---")

    image_folder = DATASET_ROOT / folder_name
    csv_path = DATASET_ROOT / csv_name

    if not image_folder.exists():
        raise FileNotFoundError(image_folder)

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)

    required_columns = {"id_code", "diagnosis"}

    if not required_columns.issubset(df.columns):
        raise ValueError(f"Unexpected CSV columns: {df.columns.tolist()}")

    # Search recursively because images may be nested
    image_files = [
        p for p in image_folder.rglob("*")
        if p.is_file() and p.suffix.lower() in
        [".png", ".jpg", ".jpeg"]
    ]

    image_map = {}

    for image_path in image_files:
        image_id = image_path.stem

        if image_id in image_map:
            analysis["duplicate_image_ids"].setdefault(
                split_name, []
            ).append(image_id)
        else:
            image_map[image_id] = image_path

    csv_ids = set(df["id_code"].astype(str))
    image_ids = set(image_map.keys())

    missing = sorted(csv_ids - image_ids)
    extra = sorted(image_ids - csv_ids)

    analysis["missing_images"][split_name] = missing

    class_distribution = {
        CLASS_NAMES[int(label)]: int(count)
        for label, count in df["diagnosis"].value_counts().items()
    }

    valid_count = 0
    split_dimensions = []

    # Inspect actual image properties
    for image_path in image_files:

        try:
            with Image.open(image_path) as img:

                img.verify()

            with Image.open(image_path) as img:

                width, height = img.size
                mode = img.mode

                valid_count += 1
                split_dimensions.append((width, height))
                all_dimensions.append((width, height))
                all_modes[mode] += 1

        except (UnidentifiedImageError, OSError, ValueError) as error:

            analysis["corrupted_images"].append({
                "file": str(image_path),
                "error": str(error)
            })

    # Save summary
    split_info = {
        "csv_rows": len(df),
        "image_files": len(image_files),
        "valid_images": valid_count,
        "missing_images": len(missing),
        "extra_images": len(extra),
        "class_distribution": class_distribution,
    }

    if split_dimensions:
        split_info["image_dimensions"] = {
            "min_width": min(w for w, h in split_dimensions),
            "max_width": max(w for w, h in split_dimensions),
            "min_height": min(h for w, h in split_dimensions),
            "max_height": max(h for w, h in split_dimensions),
        }

    analysis["splits"][split_name] = split_info
    analysis["total_images"] += len(image_files)

    print(f"CSV rows: {len(df)}")
    print(f"Image files: {len(image_files)}")
    print(f"Valid images: {valid_count}")
    print(f"Missing images: {len(missing)}")
    print(f"Extra images: {len(extra)}")
    print(f"Class distribution: {class_distribution}")

    # ======================================
    # 4. Collect Training Samples
    # ======================================

    if split_name == "train":

        for label in range(5):

            selected = df[df["diagnosis"] == label].head(3)

            for _, row in selected.iterrows():

                image_id = str(row["id_code"])

                if image_id in image_map:
                    sample_images.setdefault(label, []).append(
                        image_map[image_id]
                    )

# ==========================================
# 5. Image Dimensions CSV
# ==========================================

dimension_df = pd.DataFrame(
    all_dimensions,
    columns=["width", "height"]
)

dimension_df.to_csv(
    RESULTS_DIR / "image_dimensions.csv",
    index=False
)

# ==========================================
# 6. Sample Images Visualization
# ==========================================

fig, axes = plt.subplots(5, 3, figsize=(12, 18))

for label in range(5):

    images = sample_images.get(label, [])

    for index in range(3):

        ax = axes[label, index]
        ax.axis("off")

        if index < len(images):

            with Image.open(images[index]) as img:
                ax.imshow(img.convert("RGB"))

            ax.set_title(
                f"{CLASS_NAMES[label]} - Sample {index + 1}"
            )

        else:
            ax.set_title("Sample unavailable")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "sample_images.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 7. Final Analysis Report
# ==========================================

analysis["image_modes"] = dict(all_modes)

if all_dimensions:

    analysis["dimension_statistics"] = {
        "minimum_width": min(w for w, h in all_dimensions),
        "maximum_width": max(w for w, h in all_dimensions),
        "minimum_height": min(h for w, h in all_dimensions),
        "maximum_height": max(h for w, h in all_dimensions),
    }

analysis["total_corrupted_images"] = len(
    analysis["corrupted_images"]
)

with open(
    RESULTS_DIR / "image_analysis.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        analysis,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 60)
print("IMAGE ANALYSIS COMPLETED")
print("=" * 60)

print("Total images:", analysis["total_images"])
print("Corrupted images:", analysis["total_corrupted_images"])
print("Image modes:", dict(all_modes))
print("Results saved in:", RESULTS_DIR)
