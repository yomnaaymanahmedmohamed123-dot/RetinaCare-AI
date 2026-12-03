from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("Image_Processing/results")
SAMPLE = BASE / "experiments/sample/experiment_sample.csv"
OUT = BASE / "experiments/adaptive_pipeline"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SAMPLE)
df = df[df["split"] == "train"].copy()

def read_rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def contrast(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(gray.std())

def calculate_metrics(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    p = p[p > 0]

    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()),
        "entropy": float(-np.sum(p * np.log2(p)))
    }

# Determine threshold from TRAINING images only
training_contrasts = []

for _, row in df.iterrows():
    image = read_rgb(Path(row["image_path"]))
    training_contrasts.append(contrast(image))

threshold = float(np.median(training_contrasts))

print("ADAPTIVE PREPROCESSING")
print("Training images:", len(df))
print("Training median contrast:", round(threshold, 3))

records = []
visuals = []
clahe_operator = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

for _, row in df.iterrows():
    original_path = Path(row["image_path"])
    original = read_rgb(original_path)

    original_contrast = contrast(original)

    # Apply CLAHE only to images below the training threshold
    if original_contrast < threshold:
        lab = cv2.cvtColor(original, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        enhanced_l = clahe_operator.apply(l)
        adaptive = cv2.cvtColor(
            cv2.merge((enhanced_l, a, b)),
            cv2.COLOR_LAB2RGB
        )
        selected_method = "clahe"
    else:
        adaptive = original.copy()
        selected_method = "original"

    if adaptive.shape != (224, 224, 3):
        raise ValueError(f"Invalid image shape: {row['image_id']}")

    metrics = calculate_metrics(adaptive)

    records.append({
        "image_id": row["image_id"],
        "diagnosis": int(row["diagnosis"]),
        "original_contrast": original_contrast,
        "threshold": threshold,
        "selected_method": selected_method,
        **metrics
    })

    if len(visuals) < 8:
        visuals.append((
            str(row["image_id"]),
            original,
            adaptive,
            selected_method
        ))

results = pd.DataFrame(records)
results.to_csv(
    OUT / "adaptive_metrics_per_image.csv",
    index=False
)

# Summary of selected preprocessing methods
method_counts = results["selected_method"].value_counts().to_dict()

summary = (
    results.groupby("selected_method")[
        ["brightness", "contrast", "sharpness", "entropy"]
    ]
    .agg(["mean", "std"])
    .round(4)
)
summary.to_csv(OUT / "adaptive_metrics_summary.csv")

# Visual comparison
fig, axes = plt.subplots(
    len(visuals), 2,
    figsize=(9, 3 * len(visuals))
)

for i, (image_id, original, adaptive, method) in enumerate(visuals):
    axes[i, 0].imshow(original)
    axes[i, 0].set_title(f"{image_id} - Original")
    axes[i, 0].axis("off")

    axes[i, 1].imshow(adaptive)
    axes[i, 1].set_title(f"Adaptive - {method}")
    axes[i, 1].axis("off")

plt.tight_layout()
plt.savefig(
    OUT / "adaptive_visual_comparison.png",
    dpi=150
)
plt.close()

report = {
    "split_used": "train",
    "sample_images": int(len(df)),
    "contrast_threshold": threshold,
    "threshold_source": "median of training sample only",
    "selected_methods": {
        str(k): int(v) for k, v in method_counts.items()
    },
    "expected_rows": int(len(df)),
    "actual_rows": int(len(results)),
    "missing_values": int(results.isna().sum().sum()),
    "image_shape": [224, 224, 3],
    "status": (
        "PASSED"
        if len(results) == len(df)
        and results.isna().sum().sum() == 0
        else "CHECK REQUIRED"
    )
}

with open(OUT / "adaptive_pipeline_report.json", "w") as f:
    json.dump(report, f, indent=4)

print("\nADAPTIVE PIPELINE REPORT")
print(json.dumps(report, indent=4))

print("\nMETRICS SUMMARY:")
print(results.groupby("selected_method")[
    ["brightness", "contrast", "sharpness", "entropy"]
].mean().round(3).to_string())

print("\nOUTPUT:", OUT)
