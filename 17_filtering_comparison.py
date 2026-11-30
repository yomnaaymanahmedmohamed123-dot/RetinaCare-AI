from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent.parent
BASE = PROJECT / "Image_Processing" / "results"
SAMPLE = BASE / "experiments" / "sample" / "experiment_sample.csv"

OUT = BASE / "experiments" / "filtering"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SAMPLE)

FILTERS = {
    "original": lambda x: x.copy(),
    "gaussian": lambda x: cv2.GaussianBlur(x, (3, 3), 0.8),
    "median": lambda x: cv2.medianBlur(x, 3),
    "bilateral": lambda x: cv2.bilateralFilter(
        x, 5, 35, 35
    )
}

def calculate_metrics(image, original):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    base_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

    histogram = np.bincount(
        gray.ravel(), minlength=256
    ).astype(float)

    probabilities = histogram / histogram.sum()
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)

    original_edges = cv2.Canny(base_gray, 50, 150)
    filtered_edges = cv2.Canny(gray, 50, 150)

    edge_overlap = (
        np.logical_and(
            original_edges > 0,
            filtered_edges > 0
        ).sum()
        / max((original_edges > 0).sum(), 1)
    )

    mae = np.mean(
        np.abs(
            image.astype(np.float32)
            - original.astype(np.float32)
        )
    )

    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(laplacian.var()),
        "tenengrad": float(np.mean(gx**2 + gy**2)),
        "entropy": float(entropy),
        "mae_from_original": float(mae),
        "edge_retention": float(edge_overlap)
    }


records = []
visual_samples = []

print("=" * 60)
print("APTOS - FILTERING COMPARISON")
print("=" * 60)

for index, row in df.iterrows():

    path = Path(row["image_path"])

    bgr = cv2.imread(str(path))

    if bgr is None:
        print("SKIPPED:", row["image_id"])
        continue

    original = cv2.cvtColor(
        bgr, cv2.COLOR_BGR2RGB
    )

    if original.shape != (224, 224, 3):
        print("INVALID SHAPE:", row["image_id"])
        continue

    if index < 8:
        visual_samples.append({
            "image_id": row["image_id"],
            "original": original
        })

    for filter_name, function in FILTERS.items():

        filtered = function(original)

        if filtered.shape != original.shape:
            raise ValueError("Unexpected output shape")

        if filtered.dtype != np.uint8:
            raise ValueError("Unexpected image dtype")

        metrics = calculate_metrics(
            filtered, original
        )

        records.append({
            "image_id": row["image_id"],
            "diagnosis": int(row["diagnosis"]),
            "split": row["split"],
            "filter": filter_name,
            **metrics
        })

    if (index + 1) % 10 == 0:
        print(f"Completed sample rows: {index + 1}")


results = pd.DataFrame(records)

if results.empty:
    raise RuntimeError("No filtering results generated")

results.to_csv(
    OUT / "filtering_metrics_per_image.csv",
    index=False
)

summary = (
    results.groupby(["split", "filter"])[
        [
            "brightness",
            "contrast",
            "sharpness",
            "tenengrad",
            "entropy",
            "mae_from_original",
            "edge_retention"
        ]
    ]
    .agg(["mean", "std"])
    .round(4)
)

summary.to_csv(
    OUT / "filtering_metrics_summary.csv"
)

# Comparison chart
for metric in [
    "sharpness",
    "contrast",
    "entropy",
    "edge_retention"
]:

    pivot = results.groupby("filter")[metric].mean()

    ax = pivot.plot(
        kind="bar",
        figsize=(9, 5),
        title=f"Filtering Comparison - {metric}"
    )

    ax.set_ylabel(metric)
    ax.set_xlabel("Filtering Method")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        OUT / f"{metric}_comparison.png",
        dpi=150
    )
    plt.close()


# Visual comparison using the first eight valid images
if visual_samples:

    fig, axes = plt.subplots(
        len(visual_samples), 4,
        figsize=(14, 3 * len(visual_samples))
    )

    if len(visual_samples) == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, sample in enumerate(visual_samples):

        original = sample["original"]

        for j, (name, function) in enumerate(FILTERS.items()):

            filtered = function(original)

            axes[i, j].imshow(filtered)
            axes[i, j].set_title(name)
            axes[i, j].axis("off")

    plt.tight_layout()

    plt.savefig(
        OUT / "filtering_visual_comparison.png",
        dpi=150
    )

    plt.close()


report = {
    "sample_images": int(df.shape[0]),
    "processed_images": int(results["image_id"].nunique()),
    "filters": list(FILTERS.keys()),
    "expected_metric_rows": int(df.shape[0] * len(FILTERS)),
    "actual_metric_rows": int(len(results)),
    "missing_values": int(results.isna().sum().sum()),
    "splits_used": sorted(df["split"].unique().tolist()),
    "test_split_used": bool((df["split"] == "test").any()),
    "status": (
        "PASSED"
        if len(results) == len(df) * len(FILTERS)
        and results.isna().sum().sum() == 0
        else "CHECK REQUIRED"
    )
}

import json

with open(
    OUT / "filtering_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 60)
print("FILTERING RESULTS")
print("=" * 60)
print(json.dumps(report, indent=4))

print("\nOUTPUT FILES:")
for file in sorted(OUT.iterdir()):
    print(file.name)

print("\nFILTERING COMPARISON COMPLETED")
