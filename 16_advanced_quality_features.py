from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent.parent
DATASET = Path(
    r"C:\Users\COMPU MART\.cache\kagglehub\datasets\mariaherrerot\aptos2019\versions\3"
)

BASE = PROJECT / "Image_Processing" / "results"
PROCESSED = BASE / "processed"
OUT = BASE / "quality_control" / "advanced"
OUT.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train": "train_1.csv",
    "validation": "valid.csv",
    "test": "test.csv"
}

MODES = ["resized", "clahe"]
records = []
issues = []

def extract_roi_metrics(path):
    image = cv2.imread(str(path))

    if image is None:
        raise ValueError("Image could not be read")

    if image.shape != (224, 224, 3):
        raise ValueError(f"Invalid shape: {image.shape}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect the largest retinal foreground component.
    initial = np.uint8(gray > 10) * 255

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )

    mask = cv2.morphologyEx(
        initial, cv2.MORPH_CLOSE, kernel
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    if count <= 1:
        raise ValueError("No retinal foreground detected")

    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    roi = np.uint8(labels == largest_label)

    roi_ratio = float(roi.mean())

    if roi_ratio < 0.15 or roi_ratio > 0.99:
        raise ValueError(
            f"Suspicious ROI mask coverage: {roi_ratio:.4f}"
        )

    # Erode the mask to reduce artificial boundary effects.
    inner = cv2.erode(roi, np.ones((3, 3), np.uint8))
    if inner.sum() < 100:
        inner = roi

    pixels = gray[roi > 0].astype(np.float64)
    inner_pixels = gray[inner > 0].astype(np.float64)

    if len(pixels) == 0:
        raise ValueError("Empty ROI")

    # Shannon entropy in bits.
    histogram = np.bincount(
        pixels.astype(np.uint8), minlength=256
    ).astype(np.float64)

    probabilities = histogram / histogram.sum()
    probabilities = probabilities[probabilities > 0]

    entropy = float(
        -np.sum(probabilities * np.log2(probabilities))
    )

    # Tenengrad: mean squared Sobel gradient magnitude.
    gx = cv2.Sobel(
        gray, cv2.CV_64F, 1, 0, ksize=3
    )
    gy = cv2.Sobel(
        gray, cv2.CV_64F, 0, 1, ksize=3
    )

    tenengrad = float(
        np.mean((gx[inner > 0] ** 2) + (gy[inner > 0] ** 2))
    )

    # Laplacian sharpness within the inner ROI.
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)

    return {
        "brightness_roi": float(pixels.mean()),
        "contrast_roi": float(pixels.std()),
        "sharpness_roi": float(
            laplacian[inner > 0].var()
        ),
        "tenengrad_roi": tenengrad,
        "entropy_roi": entropy,
        "black_pixel_ratio_roi": float(np.mean(pixels <= 5)),
        "white_pixel_ratio_roi": float(np.mean(pixels >= 250)),
        "roi_mask_ratio": roi_ratio,
        "status": "PASSED"
    }


print("=" * 65)
print("APTOS - ADVANCED ROI QUALITY FEATURES")
print("=" * 65)

for split, csv_name in SPLITS.items():

    metadata = pd.read_csv(DATASET / csv_name)

    for mode in MODES:

        folder = PROCESSED / split / mode

        for row in metadata.itertuples(index=False):

            image_id = str(row.id_code)
            path = folder / f"{image_id}.png"

            if not path.exists():
                issues.append({
                    "split": split,
                    "mode": mode,
                    "image_id": image_id,
                    "error": "Missing image"
                })
                continue

            try:
                metrics = extract_roi_metrics(path)

                records.append({
                    "split": split,
                    "mode": mode,
                    "image_id": image_id,
                    "diagnosis": int(row.diagnosis),
                    **metrics
                })

            except Exception as error:
                issues.append({
                    "split": split,
                    "mode": mode,
                    "image_id": image_id,
                    "error": str(error)
                })

        print(
            f"{split}/{mode}: "
            f"{sum(r['split'] == split and r['mode'] == mode for r in records)} "
            "processed"
        )

results = pd.DataFrame(records)

if results.empty:
    raise RuntimeError("No quality features were extracted.")

results.to_csv(
    OUT / "advanced_quality_features.csv",
    index=False
)

summary = (
    results.groupby(["split", "mode", "diagnosis"])[
        [
            "brightness_roi",
            "contrast_roi",
            "sharpness_roi",
            "tenengrad_roi",
            "entropy_roi",
            "black_pixel_ratio_roi",
            "white_pixel_ratio_roi",
            "roi_mask_ratio"
        ]
    ]
    .agg(["mean", "std"])
    .round(4)
)

summary.to_csv(
    OUT / "advanced_quality_summary.csv"
)

issues_df = pd.DataFrame(issues)
issues_df.to_csv(
    OUT / "advanced_quality_issues.csv",
    index=False
)

expected = sum(
    len(pd.read_csv(DATASET / name)) * len(MODES)
    for name in SPLITS.values()
)

report = {
    "expected_image_versions": int(expected),
    "processed_image_versions": int(len(results)),
    "issues_count": int(len(issues)),
    "features": [
        "brightness_roi",
        "contrast_roi",
        "sharpness_roi",
        "tenengrad_roi",
        "entropy_roi",
        "black_pixel_ratio_roi",
        "white_pixel_ratio_roi",
        "roi_mask_ratio"
    ],
    "roi_method": "Largest connected component after threshold and morphological closing",
    "status": (
        "PASSED"
        if len(results) == expected and len(issues) == 0
        else "CHECK REQUIRED"
    ),
    "note": (
        "Descriptive image quality measurements only; "
        "they do not establish diagnostic performance."
    )
}

with open(OUT / "advanced_quality_report.json", "w") as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 65)
print("ADVANCED QUALITY SUMMARY")
print("=" * 65)
print("Expected versions:", expected)
print("Processed versions:", len(results))
print("Issues:", len(issues))
print("Status:", report["status"])

print("\nOutput files:")
for p in sorted(OUT.iterdir()):
    print(p.name, f"{p.stat().st_size:,} bytes")

if report["status"] != "PASSED":
    print("\nReview advanced_quality_issues.csv")
else:
    print("\nADVANCED QUALITY FEATURES COMPLETED")
