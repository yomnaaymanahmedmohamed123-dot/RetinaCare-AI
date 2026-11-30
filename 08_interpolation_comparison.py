from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = Path(
    r"C:\Users\COMPU MART\.cache\kagglehub\datasets\mariaherrerot\aptos2019\versions\3"
)

ORIGINAL_DIR = DATASET_DIR / "train_images"

SAMPLE_CSV = (
    PROJECT_DIR / "Image_Processing" / "results"
    / "experiments" / "sample" / "experiment_sample.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR / "Image_Processing" / "results"
    / "experiments" / "interpolation"
)

TARGET_SIZE = (224, 224)

METHODS = {
    "AREA": cv2.INTER_AREA,
    "LINEAR": cv2.INTER_LINEAR,
    "CUBIC": cv2.INTER_CUBIC,
    "LANCZOS4": cv2.INTER_LANCZOS4,
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("APTOS 2019 - ORIGINAL IMAGE INTERPOLATION COMPARISON")
print("=" * 60)

if not ORIGINAL_DIR.exists():
    raise FileNotFoundError(ORIGINAL_DIR)

if not SAMPLE_CSV.exists():
    raise FileNotFoundError(SAMPLE_CSV)

df = pd.read_csv(SAMPLE_CSV)

train_df = df[df["split"] == "train"].copy()

selected = (
    train_df.groupby("diagnosis", group_keys=False)
    .head(5)
    .reset_index(drop=True)
)

if len(selected) != 25:
    raise ValueError(f"Expected 25 images, found {len(selected)}")

print("Building original image index...")

image_index = {
    p.stem: p
    for p in ORIGINAL_DIR.rglob('*')
    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
}

records = []
visual_samples = []

def resize_image(image, method):
    h, w = image.shape[:2]

    scale = min(
        TARGET_SIZE[0] / w,
        TARGET_SIZE[1] / h
    )

    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))

    resized = cv2.resize(
        image,
        (nw, nh),
        interpolation=method
    )

    canvas = np.zeros(
        (224, 224, 3),
        dtype=np.uint8
    )

    x = (224 - nw) // 2
    y = (224 - nh) // 2

    canvas[y:y+nh, x:x+nw] = resized

    return canvas


def metrics(image):
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )
    }


for i, row in selected.iterrows():

    image_id = str(row["image_id"])

    if image_id not in image_index:
        raise FileNotFoundError(
            f"Original image not found: {image_id}"
        )

    path = image_index[image_id]

    bgr = cv2.imread(str(path))

    if bgr is None:
        raise ValueError(f"Cannot read: {path}")

    rgb = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2RGB
    )

    original_height, original_width = rgb.shape[:2]

    if len(visual_samples) < 5:
        visual_samples.append((image_id, rgb))

    for method_name, method in METHODS.items():

        result = resize_image(rgb, method)

        records.append({
            "image_id": image_id,
            "diagnosis": int(row["diagnosis"]),
            "original_width": original_width,
            "original_height": original_height,
            "method": method_name,
            "output_shape": "224x224x3",
            **metrics(result)
        })

    print(f"Processed {i + 1}/{len(selected)}")


results = pd.DataFrame(records)

results.to_csv(
    OUTPUT_DIR / "interpolation_metrics_per_image.csv",
    index=False
)

summary = (
    results.groupby("method")
    [["brightness", "contrast", "sharpness"]]
    .agg(["mean", "std"])
    .round(4)
)

summary.to_csv(
    OUTPUT_DIR / "interpolation_metrics_summary.csv"
)

fig, axes = plt.subplots(
    len(visual_samples),
    len(METHODS) + 1,
    figsize=(15, 15)
)

for i, (image_id, original) in enumerate(visual_samples):

    axes[i, 0].imshow(original)
    axes[i, 0].set_title("Original")
    axes[i, 0].axis("off")

    for j, (name, method) in enumerate(METHODS.items(), 1):

        result = resize_image(original, method)

        axes[i, j].imshow(result)
        axes[i, j].set_title(name)
        axes[i, j].axis("off")

plt.tight_layout()

visual_path = OUTPUT_DIR / "interpolation_visual_comparison.png"

plt.savefig(
    visual_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close()

metadata = {
    "sample_images": len(selected),
    "methods": list(METHODS.keys()),
    "total_runs": len(results),
    "target_size": [224, 224],
    "source": "Original training images",
    "validation": "PASSED"
}

with open(
    OUTPUT_DIR / "experiment_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=4)

assert len(results) == 100
assert results.isnull().sum().sum() == 0
assert results["original_width"].nunique() > 0

print("\n" + "=" * 60)
print("ORIGINAL IMAGE INTERPOLATION COMPLETED")
print("=" * 60)

print("Images:", len(selected))
print("Methods:", len(METHODS))
print("Total runs:", len(results))
print("\nOriginal dimensions:")
print(
    results[["original_width", "original_height"]]
    .drop_duplicates()
    .head(10)
)
print("\nMetrics summary:")
print(summary)
print("\nSaved:", OUTPUT_DIR)
print("VALIDATION: PASSED")

