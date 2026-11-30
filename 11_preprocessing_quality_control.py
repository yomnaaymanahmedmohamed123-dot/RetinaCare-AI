from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
BASE = PROJECT / "Image_Processing" / "results"
PROCESSED = BASE / "processed"
OUT = BASE / "quality_control"

OUT.mkdir(parents=True, exist_ok=True)

DATASET = Path(
    r"C:\Users\COMPU MART\.cache\kagglehub\datasets\mariaherrerot\aptos2019\versions\3"
)

SPLITS = {
    "train": "train_1.csv",
    "validation": "valid.csv",
    "test": "test.csv"
}

SAMPLE_PER_CLASS = 2
RANDOM_STATE = 42

print("=" * 65)
print("APTOS 2019 - PREPROCESSING QUALITY CONTROL")
print("=" * 65)

records = []
visuals = []
issues = []

def inspect_image(path):
    with Image.open(path) as img:
        rgb = np.asarray(img.convert("RGB"))

    if rgb.shape != (224, 224, 3):
        raise ValueError(f"Incorrect shape: {rgb.shape}")

    if rgb.dtype != np.uint8:
        raise ValueError("Incorrect data type")

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "black_pixel_ratio": float(np.mean(gray <= 5)),
        "white_pixel_ratio": float(np.mean(gray >= 250)),
        "sharpness": float(
            cv2.Laplacian(gray, cv2.CV_64F).var()
        ),
        "image": rgb
    }

for split, csv_name in SPLITS.items():

    print(f"\n--- {split.upper()} ---")

    df = pd.read_csv(DATASET / csv_name)

    for mode in ["resized", "clahe"]:

        folder = PROCESSED / split / mode

        if not folder.exists():
            issues.append(f"Missing folder: {split}/{mode}")
            continue

        expected_ids = set(df["id_code"].astype(str))
        files = {
            p.stem: p for p in folder.glob("*.png")
        }

        missing = expected_ids - set(files)
        extra = set(files) - expected_ids

        print(
            f"{mode}: {len(files)} files | "
            f"Missing: {len(missing)} | Extra: {len(extra)}"
        )

        if missing or extra:
            issues.append(
                f"{split}/{mode}: file coverage mismatch"
            )

        for _, row in df.iterrows():

            image_id = str(row["id_code"])
            path = files.get(image_id)

            if path is None:
                continue

            try:
                metrics = inspect_image(path)
                metrics.pop("image")

                records.append({
                    "split": split,
                    "mode": mode,
                    "image_id": image_id,
                    "diagnosis": int(row["diagnosis"]),
                    **metrics
                })

            except Exception as error:
                issues.append(
                    f"{split}/{mode}/{image_id}: {error}"
                )

    # Balanced visual samples from each class
    if split in ["train", "validation", "test"]:

        for diagnosis, group in df.groupby("diagnosis"):

            selected = group.sample(
                n=min(SAMPLE_PER_CLASS, len(group)),
                random_state=RANDOM_STATE
            )

            for _, row in selected.iterrows():

                image_id = str(row["id_code"])

                original_path = (
                    PROCESSED / split / "resized"
                    / f"{image_id}.png"
                )

                clahe_path = (
                    PROCESSED / split / "clahe"
                    / f"{image_id}.png"
                )

                if original_path.exists() and clahe_path.exists():

                    with Image.open(original_path) as img:
                        original = np.asarray(img.convert("RGB"))

                    with Image.open(clahe_path) as img:
                        enhanced = np.asarray(img.convert("RGB"))

                    visuals.append((
                        split, image_id, int(diagnosis),
                        original, enhanced
                    ))

# Save all image metrics
results = pd.DataFrame(records)

if results.empty:
    raise RuntimeError("No images were inspected.")

metrics_path = OUT / "image_quality_metrics.csv"
results.to_csv(metrics_path, index=False)

# Summary by split and preprocessing mode
summary = (
    results.groupby(["split", "mode"])[
        [
            "brightness",
            "contrast",
            "black_pixel_ratio",
            "white_pixel_ratio",
            "sharpness"
        ]
    ]
    .agg(["mean", "std", "min", "max"])
    .round(4)
)

summary.to_csv(OUT / "image_quality_summary.csv")

# Class-level comparison
class_summary = (
    results.groupby(["split", "mode", "diagnosis"])[
        ["brightness", "contrast", "sharpness"]
    ]
    .mean()
    .round(4)
)

class_summary.to_csv(OUT / "class_quality_summary.csv")

# Visual comparison
if visuals:

    fig, axes = plt.subplots(
        len(visuals), 2,
        figsize=(9, 3 * len(visuals))
    )

    if len(visuals) == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, item in enumerate(visuals):

        split, image_id, diagnosis, original, enhanced = item

        axes[i, 0].imshow(original)
        axes[i, 0].set_title(
            f"Original | {split} | Class {diagnosis}"
        )

        axes[i, 1].imshow(enhanced)
        axes[i, 1].set_title("CLAHE")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        OUT / "preprocessing_visual_review.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()

# Final report
report = {
    "total_images_inspected": int(
        results["image_id"].nunique()
    ),
    "total_image_versions": len(results),
    "splits": {
        split: int(
            results[results["split"] == split]["image_id"].nunique()
        )
        for split in SPLITS
    },
    "modes": ["resized", "clahe"],
    "visual_samples": len(visuals),
    "issues_count": len(issues),
    "issues": issues,
    "structural_status": (
        "PASSED" if not issues else "CHECK REQUIRED"
    ),
    "note": (
        "Image quality metrics are descriptive and do not "
        "establish clinical diagnostic improvement."
    )
}

with open(
    OUT / "quality_control_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 65)
print("QUALITY CONTROL COMPLETED")
print("=" * 65)

print("Image versions:", len(results))
print("Visual samples:", len(visuals))
print("Issues:", len(issues))
print("Status:", report["structural_status"])

print("\nQuality summary:")
print(summary)

print("\nSaved files:")
for path in sorted(OUT.iterdir()):
    if path.is_file():
        print(path.name, f"({path.stat().st_size:,} bytes)")

print("\nOutput:", OUT)
