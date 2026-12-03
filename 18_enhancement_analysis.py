from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("Image_Processing/results")
SAMPLE = BASE / "experiments/sample/experiment_sample.csv"
OUT = BASE / "experiments/enhancement"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SAMPLE)

# Use TRAINING only for enhancement selection
df = df[df["split"] == "train"].copy()

def gamma_correction(img, gamma):
    table = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ]).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img, table)

def global_equalization(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.equalizeHist(l)
    return cv2.cvtColor(
        cv2.merge((l, a, b)),
        cv2.COLOR_LAB2RGB
    )

def metrics(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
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

methods = [
    "original",
    "clahe",
    "gamma_0.8",
    "gamma_1.2",
    "global_equalization"
]

records = []
visuals = []

print("ENHANCEMENT ANALYSIS")
print("Training images:", len(df))

for idx, row in df.iterrows():

    original_path = Path(row["image_path"])
    original_bgr = cv2.imread(str(original_path))

    if original_bgr is None:
        raise RuntimeError(f"Cannot read {original_path}")

    original = cv2.cvtColor(
        original_bgr, cv2.COLOR_BGR2RGB
    )

    clahe_path = Path(
        str(original_path).replace(
            "resized", "clahe"
        )
    )

    clahe_bgr = cv2.imread(str(clahe_path))

    if clahe_bgr is None:
        raise RuntimeError(f"Missing CLAHE: {clahe_path}")

    clahe = cv2.cvtColor(
        clahe_bgr, cv2.COLOR_BGR2RGB
    )

    images = {
        "original": original,
        "clahe": clahe,
        "gamma_0.8": gamma_correction(original, 0.8),
        "gamma_1.2": gamma_correction(original, 1.2),
        "global_equalization": global_equalization(original)
    }

    for name, img in images.items():

        if img.shape != (224, 224, 3):
            raise ValueError(f"Invalid shape: {row['image_id']}")

        records.append({
            "image_id": row["image_id"],
            "diagnosis": int(row["diagnosis"]),
            "method": name,
            **metrics(img)
        })

    if len(visuals) < 6:
        visuals.append((row["image_id"], images))

    if (len(records) // len(methods)) % 10 == 0:
        print("Processed:", len(records) // len(methods))

results = pd.DataFrame(records)

results.to_csv(
    OUT / "enhancement_metrics_per_image.csv",
    index=False
)

summary = (
    results.groupby("method")[
        ["brightness", "contrast", "sharpness", "entropy"]
    ]
    .agg(["mean", "std"])
    .round(4)
)

summary.to_csv(
    OUT / "enhancement_metrics_summary.csv"
)

# Metrics comparison charts
for metric in ["brightness", "contrast", "sharpness", "entropy"]:

    values = results.groupby("method")[metric].mean()

    ax = values.plot(
        kind="bar",
        figsize=(10, 5),
        title=f"Enhancement Comparison - {metric}"
    )

    ax.set_ylabel(metric)
    ax.set_xlabel("Enhancement Method")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUT / f"{metric}_comparison.png", dpi=150)
    plt.close()

# Visual comparison
fig, axes = plt.subplots(
    len(visuals), len(methods),
    figsize=(16, 3 * len(visuals))
)

for i, (image_id, images) in enumerate(visuals):
    for j, name in enumerate(methods):
        axes[i, j].imshow(images[name])
        axes[i, j].set_title(name)
        axes[i, j].axis("off")

plt.tight_layout()
plt.savefig(
    OUT / "enhancement_visual_comparison.png",
    dpi=150
)
plt.close()

report = {
    "split_used": "train",
    "sample_images": int(df.shape[0]),
    "methods": methods,
    "expected_rows": int(len(df) * len(methods)),
    "actual_rows": int(len(results)),
    "missing_values": int(results.isna().sum().sum()),
    "image_shape": [224, 224, 3],
    "status": (
        "PASSED"
        if len(results) == len(df) * len(methods)
        and results.isna().sum().sum() == 0
        else "CHECK REQUIRED"
    )
}

with open(OUT / "enhancement_report.json", "w") as f:
    json.dump(report, f, indent=4)

print("\nENHANCEMENT REPORT")
print(json.dumps(report, indent=4))
print("\nSUMMARY:")
print(results.groupby("method")[
    ["brightness", "contrast", "sharpness", "entropy"]
].mean().round(3).to_string())

print("\nOUTPUT:", OUT)
