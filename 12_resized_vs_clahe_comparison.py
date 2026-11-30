from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("Image_Processing/results")
INPUT = BASE / "quality_control" / "image_quality_metrics.csv"
OUT = BASE / "comparison"
OUT.mkdir(parents=True, exist_ok=True)

METRICS = [
    "brightness",
    "contrast",
    "black_pixel_ratio",
    "white_pixel_ratio",
    "sharpness",
]

print("=" * 60)
print("RESIZED VS CLAHE - PAIRED COMPARISON")
print("=" * 60)

df = pd.read_csv(INPUT)

keys = ["split", "image_id", "diagnosis"]

# Separate the two preprocessing modes
resized = df[df["mode"] == "resized"].copy()
clahe = df[df["mode"] == "clahe"].copy()

# Keep only required columns
resized = resized[keys + METRICS]
clahe = clahe[keys + METRICS]

# Rename metric columns
resized = resized.rename(
    columns={m: f"{m}_resized" for m in METRICS}
)
clahe = clahe.rename(
    columns={m: f"{m}_clahe" for m in METRICS}
)

# Pair images using their identifiers
paired = resized.merge(
    clahe,
    on=keys,
    how="outer",
    validate="one_to_one",
    indicator=True,
)

print("\nPAIRING RESULTS")
print("Total paired rows:", len(paired))
print("\nMerge status:")
print(paired["_merge"].value_counts())

# Verify every image has both versions
unmatched = paired[paired["_merge"] != "both"]

if len(unmatched) > 0:
    print("\nERROR: Some images do not have both versions.")
    print(unmatched[keys + ["_merge"]].head(10))
    raise ValueError("Incomplete image pairs detected.")

paired = paired.drop(columns="_merge")

# Calculate absolute and percentage changes
EPSILON = 1e-12

undefined_percent_changes = {}
unexpected_percent_change_nans = {}

for metric in METRICS:
    old = paired[f"{metric}_resized"]
    new = paired[f"{metric}_clahe"]

    paired[f"{metric}_difference"] = new - old

    valid_baseline = old.abs() > EPSILON

    percent_change = (
        ((new - old) / old.abs()) * 100
    )

    paired[f"{metric}_percent_change"] = (
        percent_change.where(valid_baseline)
    )

    # NaN caused by a zero original value is expected.
    expected_undefined = (
        old.notna()
        & new.notna()
        & (~valid_baseline)
    )

    undefined_percent_changes[metric] = int(
        expected_undefined.sum()
    )

    # NaN despite both measurements existing
    # and the original value being non-zero is unexpected.
    unexpected_nan = (
        paired[f"{metric}_percent_change"].isna()
        & old.notna()
        & new.notna()
        & valid_baseline
    )

    unexpected_percent_change_nans[metric] = int(
        unexpected_nan.sum()
    )

# Save paired results
paired.to_csv(
    OUT / "paired_image_comparison.csv",
    index=False,
)

# Overall summary by split
summary_rows = []

for split, group in paired.groupby("split"):
    for metric in METRICS:
        summary_rows.append({
            "split": split,
            "metric": metric,
            "resized_mean": group[f"{metric}_resized"].mean(),
            "clahe_mean": group[f"{metric}_clahe"].mean(),
            "mean_difference": group[f"{metric}_difference"].mean(),
            "mean_percent_change": group[
                f"{metric}_percent_change"
            ].mean(),
        })

summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT / "comparison_summary.csv", index=False)

# Summary by split and diagnosis
class_rows = []

for (split, diagnosis), group in paired.groupby(
    ["split", "diagnosis"]
):
    for metric in METRICS:
        class_rows.append({
            "split": split,
            "diagnosis": int(diagnosis),
            "metric": metric,
            "resized_mean": group[f"{metric}_resized"].mean(),
            "clahe_mean": group[f"{metric}_clahe"].mean(),
            "mean_difference": group[f"{metric}_difference"].mean(),
            "mean_percent_change": group[
                f"{metric}_percent_change"
            ].mean(),
        })

class_summary = pd.DataFrame(class_rows)
class_summary.to_csv(
    OUT / "class_comparison_summary.csv",
    index=False,
)

# Generate comparison plots
for metric in METRICS:
    plot_data = summary[summary["metric"] == metric]

    x = np.arange(len(plot_data))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - width / 2,
        plot_data["resized_mean"],
        width,
        label="Resized",
    )
    ax.bar(
        x + width / 2,
        plot_data["clahe_mean"],
        width,
        label="CLAHE",
    )

    ax.set_title(f"Resized vs CLAHE - {metric}")
    ax.set_xlabel("Dataset split")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_xticks(x)
    ax.set_xticklabels(plot_data["split"])
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUT / f"{metric}_comparison.png",
        dpi=150,
    )
    plt.close(fig)

# Final validation

expected_images = len(resized)

raw_metric_columns = [
    f"{metric}_{version}"
    for metric in METRICS
    for version in ["resized", "clahe"]
]

missing_raw_measurements = int(
    paired[raw_metric_columns].isna().sum().sum()
)

total_expected_undefined = sum(
    undefined_percent_changes.values()
)

total_unexpected_nan = sum(
    unexpected_percent_change_nans.values()
)

report = {
    "total_source_rows": int(len(df)),
    "resized_images": int(len(resized)),
    "clahe_images": int(len(clahe)),
    "paired_images": int(len(paired)),
    "unmatched_images": int(len(unmatched)),

    # Includes expected undefined percentage changes.
    "total_nan_cells": int(paired.isna().sum().sum()),

    # Actual missing measurements.
    "missing_raw_measurements": missing_raw_measurements,

    # Mathematically expected undefined percentage changes.
    "undefined_percent_changes_due_to_zero_baseline":
        undefined_percent_changes,

    # Unexpected NaNs that need investigation.
    "unexpected_percent_change_nans":
        unexpected_percent_change_nans,

    "metrics_compared": METRICS,

    "status": (
        "PASSED"
        if len(paired) == expected_images
        and len(unmatched) == 0
        and missing_raw_measurements == 0
        and total_unexpected_nan == 0
        else "FAILED"
    ),
}

with open(OUT / "comparison_report.json", "w") as f:
    json.dump(report, f, indent=4)

print("\nFINAL VALIDATION")
print("Resized images:", len(resized))
print("CLAHE images:", len(clahe))
print("Paired images:", len(paired))
print("Unmatched images:", len(unmatched))
print("Missing raw measurements:", missing_raw_measurements)
print("Expected undefined percentage changes:", total_expected_undefined)
print("Unexpected percentage-change NaNs:", total_unexpected_nan)
print("Status:", report["status"])

print("\nSaved files:")
for file in sorted(OUT.iterdir()):
    print("-", file.name)

if report["status"] != "PASSED":
    raise ValueError("Comparison validation failed.")

print("\nCOMPARISON COMPLETED SUCCESSFULLY")