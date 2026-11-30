
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1. PROJECT PATHS AND EXPERIMENT SETTINGS
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

SAMPLE_CSV = (
    PROJECT_DIR
    / "Image_Processing"
    / "results"
    / "experiments"
    / "sample"
    / "experiment_sample.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "Image_Processing"
    / "results"
    / "experiments"
    / "clahe_parameters"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLIP_LIMITS = [1.0, 2.0, 3.0]

TILE_GRIDS = [
    (4, 4),
    (8, 8),
    (16, 16)
]

CLASS_NAMES = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}

RANDOM_SEED = 42


# =========================================================
# 2. LOAD AND VALIDATE SAMPLE
# =========================================================

print("=" * 65)
print("APTOS 2019 - CLAHE PARAMETER COMPARISON")
print("=" * 65)

if not SAMPLE_CSV.is_file():
    raise FileNotFoundError(
        f"Sample CSV not found: {SAMPLE_CSV}"
    )

sample_df = pd.read_csv(SAMPLE_CSV)

required_columns = {
    "image_id",
    "diagnosis",
    "split",
    "image_path"
}

missing_columns = required_columns - set(sample_df.columns)

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if sample_df.empty:
    raise ValueError("Experiment sample is empty.")

if sample_df["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs detected.")

if not sample_df["diagnosis"].isin(range(5)).all():
    raise ValueError("Invalid diagnosis labels.")

if not sample_df["split"].isin(
    ["train", "validation"]
).all():
    raise ValueError("Unexpected split name.")

missing_images = [
    str(path)
    for path in sample_df["image_path"]
    if not Path(str(path)).is_file()
]

if missing_images:
    raise FileNotFoundError(
        f"{len(missing_images)} images are missing.\n"
        f"First missing image: {missing_images[0]}"
    )

print("Sample images:", len(sample_df))
print("Unique IDs:", sample_df["image_id"].nunique())
print("Splits:", sorted(sample_df["split"].unique()))
print("Sample validation: PASSED")


# =========================================================
# 3. IMAGE QUALITY METRICS
# =========================================================

def calculate_entropy(gray_image):

    histogram = cv2.calcHist(
        [gray_image],
        [0],
        None,
        [256],
        [0, 256]
    ).flatten()

    probabilities = histogram / max(histogram.sum(), 1)

    probabilities = probabilities[probabilities > 0]

    return float(
        -np.sum(
            probabilities * np.log2(probabilities)
        )
    )


def calculate_metrics(rgb_image):

    lab_image = cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2LAB
    )

    luminance = lab_image[:, :, 0]

    gray_image = cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2GRAY
    )

    sobel_x = cv2.Sobel(
        gray_image,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    sobel_y = cv2.Sobel(
        gray_image,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    tenengrad = np.mean(
        sobel_x ** 2 + sobel_y ** 2
    )

    return {
        "brightness_mean": float(np.mean(luminance)),

        "contrast_std": float(np.std(luminance)),

        "sharpness_laplacian": float(
            cv2.Laplacian(
                gray_image,
                cv2.CV_64F
            ).var()
        ),

        "tenengrad": float(tenengrad),

        "entropy": calculate_entropy(gray_image)
    }


# =========================================================
# 4. APPLY CLAHE ON LAB L CHANNEL
# =========================================================

def apply_clahe(rgb_image, clip_limit, tile_grid):

    lab_image = cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2LAB
    )

    l_channel, a_channel, b_channel = cv2.split(
        lab_image
    )

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid
    )

    enhanced_l = clahe.apply(l_channel)

    enhanced_lab = cv2.merge(
        (enhanced_l, a_channel, b_channel)
    )

    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    return enhanced_rgb


# =========================================================
# 5. EXPERIMENT CONFIGURATIONS
# =========================================================

configurations = [
    (clip, grid)
    for clip in CLIP_LIMITS
    for grid in TILE_GRIDS
]

records = []

total_runs = len(sample_df) * (
    1 + len(configurations)
)

completed_runs = 0

print("\nTotal experiment runs:", total_runs)

# =========================================================
# 6. RUN EXPERIMENTS
# =========================================================

print("\nRUNNING EXPERIMENTS...")

for index, row in sample_df.iterrows():

    image_path = Path(str(row["image_path"]))

    bgr_image = cv2.imread(str(image_path))

    if bgr_image is None:
        raise ValueError(
            f"Cannot read image: {image_path}"
        )

    original_rgb = cv2.cvtColor(
        bgr_image,
        cv2.COLOR_BGR2RGB
    )

    if original_rgb.shape != (224, 224, 3):
        raise ValueError(
            f"Unexpected image shape: "
            f"{original_rgb.shape} - {row['image_id']}"
        )

    common_data = {
        "image_id": str(row["image_id"]),
        "diagnosis": int(row["diagnosis"]),
        "class_name": CLASS_NAMES[int(row["diagnosis"])],
        "split": str(row["split"])
    }

    # -----------------------------------------------------
    # BASELINE
    # -----------------------------------------------------

    baseline_metrics = calculate_metrics(original_rgb)

    records.append({
        **common_data,
        "method": "Baseline",
        "clip_limit": 0.0,
        "tile_grid": "baseline",
        **baseline_metrics
    })

    completed_runs += 1

    # -----------------------------------------------------
    # CLAHE CONFIGURATIONS
    # -----------------------------------------------------

    for clip_limit, tile_grid in configurations:

        enhanced_rgb = apply_clahe(
            original_rgb,
            clip_limit,
            tile_grid
        )

        metrics = calculate_metrics(enhanced_rgb)

        records.append({
            **common_data,
            "method": "CLAHE",
            "clip_limit": clip_limit,
            "tile_grid": (
                f"{tile_grid[0]}x{tile_grid[1]}"
            ),
            **metrics
        })

        completed_runs += 1

    if (index + 1) % 10 == 0 or index + 1 == len(sample_df):

        print(
            f"Processed images: {index + 1}/{len(sample_df)}"
            f" | Runs: {completed_runs}/{total_runs}"
        )


# =========================================================
# 7. SAVE PER-IMAGE METRICS
# =========================================================

results_df = pd.DataFrame(records)

if len(results_df) != total_runs:
    raise AssertionError(
        f"Expected {total_runs} rows, "
        f"got {len(results_df)}"
    )

if results_df.isnull().any().any():
    raise ValueError("Missing metric values detected.")

per_image_csv = (
    OUTPUT_DIR / "clahe_metrics_per_image.csv"
)

results_df.to_csv(
    per_image_csv,
    index=False,
    encoding="utf-8-sig"
)

print("\nPer-image metrics saved.")


# =========================================================
# 8. SUMMARY BY SPLIT AND CLASS
# =========================================================

summary_df = (
    results_df
    .groupby(
        [
            "split",
            "diagnosis",
            "class_name",
            "method",
            "clip_limit",
            "tile_grid"
        ],
        as_index=False
    )
    .agg({
        "brightness_mean": "mean",
        "contrast_std": "mean",
        "sharpness_laplacian": "mean",
        "tenengrad": "mean",
        "entropy": "mean"
    })
)

summary_csv = (
    OUTPUT_DIR / "clahe_metrics_summary.csv"
)

summary_df.to_csv(
    summary_csv,
    index=False,
    encoding="utf-8-sig"
)

print("Summary metrics saved.")


# =========================================================
# 9. VISUAL COMPARISON
# =========================================================

representative_images = []

for class_id in range(5):

    selected = sample_df[
        (sample_df["split"] == "train")
        & (sample_df["diagnosis"] == class_id)
    ]

    if selected.empty:
        raise ValueError(
            f"No training image for class {class_id}"
        )

    representative_images.append(
        selected.iloc[0]
    )


fig, axes = plt.subplots(
    nrows=5,
    ncols=10,
    figsize=(23, 13)
)

for row_index, sample_row in enumerate(
    representative_images
):

    image_path = Path(
        str(sample_row["image_path"])
    )

    bgr_image = cv2.imread(str(image_path))

    original_rgb = cv2.cvtColor(
        bgr_image,
        cv2.COLOR_BGR2RGB
    )

    # Baseline
    axes[row_index, 0].imshow(original_rgb)

    axes[row_index, 0].set_title(
        "Baseline",
        fontsize=8
    )

    class_id = int(sample_row["diagnosis"])

    axes[row_index, 0].set_ylabel(
        f"Class {class_id}\n{CLASS_NAMES[class_id]}",
        fontsize=8
    )

    axes[row_index, 0].axis("off")

    # CLAHE configurations
    for col_index, (clip, grid) in enumerate(
        configurations,
        start=1
    ):

        enhanced_rgb = apply_clahe(
            original_rgb,
            clip,
            grid
        )

        axes[row_index, col_index].imshow(
            enhanced_rgb
        )

        axes[row_index, col_index].set_title(
            f"Clip={clip}\nGrid={grid[0]}x{grid[1]}",
            fontsize=7
        )

        axes[row_index, col_index].axis("off")


fig.suptitle(
    "APTOS 2019 - CLAHE Parameter Comparison",
    fontsize=15
)

plt.tight_layout()

visual_path = (
    OUTPUT_DIR / "clahe_visual_comparison.png"
)

plt.savefig(
    visual_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# =========================================================
# 10. METRIC COMPARISON CHART
# =========================================================

chart_df = (
    results_df
    .groupby(
        ["method", "clip_limit", "tile_grid"],
        as_index=False
    )
    .agg({
        "brightness_mean": "mean",
        "contrast_std": "mean",
        "sharpness_laplacian": "mean",
        "tenengrad": "mean",
        "entropy": "mean"
    })
)

metrics = [
    "brightness_mean",
    "contrast_std",
    "sharpness_laplacian",
    "tenengrad",
    "entropy"
]

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 9)
)

for ax, metric in zip(axes.flat, metrics):

    labels = []

    for _, item in chart_df.iterrows():

        if item["method"] == "Baseline":
            labels.append("Baseline")
        else:
            labels.append(
                f"{item['clip_limit']}-"
                f"{item['tile_grid']}"
            )

    ax.bar(
        range(len(chart_df)),
        chart_df[metric]
    )

    ax.set_title(metric.replace("_", " ").title())

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(
        labels,
        rotation=75,
        fontsize=7
    )

    ax.grid(axis="y", alpha=0.2)


axes.flat[-1].axis("off")

fig.suptitle(
    "CLAHE - Average Image Quality Metrics",
    fontsize=15
)

plt.tight_layout()

metrics_chart_path = (
    OUTPUT_DIR / "clahe_metrics_comparison.png"
)

plt.savefig(
    metrics_chart_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# =========================================================
# 11. FINAL VALIDATION
# =========================================================

expected_configurations = 1 + (
    len(CLIP_LIMITS) * len(TILE_GRIDS)
)

expected_summary_rows = (
    sample_df["split"].nunique()
    * sample_df["diagnosis"].nunique()
    * expected_configurations
)

assert completed_runs == total_runs

assert len(results_df) == (
    len(sample_df) * expected_configurations
)

assert results_df["image_id"].nunique() == len(sample_df)

assert len(summary_df) == expected_summary_rows

assert results_df.isnull().sum().sum() == 0

# Save experiment metadata
metadata = {
    "dataset": "APTOS 2019",
    "sample_images": int(len(sample_df)),
    "unique_ids": int(results_df["image_id"].nunique()),
    "configurations_per_image": expected_configurations,
    "total_runs": int(total_runs),
    "clip_limits": CLIP_LIMITS,
    "tile_grids": [list(grid) for grid in TILE_GRIDS],
    "color_space": "LAB",
    "enhancement_channel": "L",
    "target_size": [224, 224],
    "random_seed": RANDOM_SEED,
    "validation": "PASSED"
}

metadata_path = (
    OUTPUT_DIR / "experiment_metadata.json"
)

metadata_path.write_text(
    json.dumps(metadata, indent=4),
    encoding="utf-8"
)


# =========================================================
# 12. FINAL REPORT
# =========================================================

print("\n" + "=" * 65)
print("CLAHE PARAMETER COMPARISON COMPLETED")
print("=" * 65)

print("Sample images:", len(sample_df))
print("Configurations per image:", expected_configurations)
print("Total runs:", total_runs)
print("Summary rows:", len(summary_df))

print("\nSAVED FILES:")

print("1.", per_image_csv)
print("2.", summary_csv)
print("3.", visual_path)
print("4.", metrics_chart_path)
print("5.", metadata_path)

print("\nVALIDATION: PASSED")
print("=" * 65)
