from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_DIR / "Image_Processing/results/experiments/sample/experiment_sample.csv"

ORIGINAL_DIR = Path(
    r"C:\Users\COMPU MART\.cache\kagglehub\datasets\mariaherrerot\aptos2019\versions\3\train_images"
)

OUT_DIR = PROJECT_DIR / "Image_Processing/results/experiments/retinal_roi"
CROP_DIR = OUT_DIR / "crops"
RESIZED_DIR = OUT_DIR / "resized"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)
RESIZED_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SIZE = 224
SAMPLE_LIMIT = 25

print("=" * 60)
print("APTOS 2019 - RETINAL ROI EXTRACTION EXPERIMENT")
print("=" * 60)

# Load sample and build recursive index of original training images
sample = pd.read_csv(SAMPLE_CSV)
sample = sample[sample["split"].astype(str).str.lower() == "train"].head(SAMPLE_LIMIT)

print("\nBuilding original image index...")
image_index = {}

for path in ORIGINAL_DIR.rglob("*"):
    if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        image_index[path.stem] = path

records = []
visuals = []

for i, row in enumerate(sample.itertuples(index=False), start=1):
    image_id = str(row.image_id)

    if image_id not in image_index:
        print(f"SKIPPED: {image_id} not found")
        continue

    image_path = image_index[image_id]
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"SKIPPED: cannot read {image_id}")
        continue

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect the main non-black retinal region
    mask = np.uint8(gray > 10) * 255

    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        print(f"SKIPPED: no ROI detected for {image_id}")
        continue

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    # Add a small margin around the detected region
    margin = int(0.02 * max(w, h))
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(width, x + w + margin)
    y2 = min(height, y + h + margin)

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        print(f"SKIPPED: empty crop for {image_id}")
        continue

    crop_h, crop_w = crop.shape[:2]

    # Preserve aspect ratio by padding to a square before resizing
    side = max(crop_w, crop_h)
    square = np.zeros((side, side, 3), dtype=np.uint8)

    offset_x = (side - crop_w) // 2
    offset_y = (side - crop_h) // 2
    square[offset_y:offset_y + crop_h, offset_x:offset_x + crop_w] = crop

    resized = cv2.resize(
        square, (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_CUBIC
    )

    cv2.imwrite(str(CROP_DIR / f"{image_id}.png"), crop)
    cv2.imwrite(str(RESIZED_DIR / f"{image_id}.png"), resized)

    crop_area_ratio = (crop_w * crop_h) / (width * height)
    roi_mask_ratio = np.count_nonzero(mask) / (width * height)

    records.append({
        "image_id": image_id,
        "original_width": width,
        "original_height": height,
        "crop_width": crop_w,
        "crop_height": crop_h,
        "crop_area_ratio": crop_area_ratio,
        "roi_mask_ratio": roi_mask_ratio,
        "crop_path": str(CROP_DIR / f"{image_id}.png"),
        "resized_path": str(RESIZED_DIR / f"{image_id}.png"),
        "status": "PASSED"
    })

    if len(visuals) < 12:
        visuals.append((image_id, image, mask, resized))

    print(f"Processed {i}/{len(sample)}")

# Save measurements
results = pd.DataFrame(records)
results.to_csv(OUT_DIR / "roi_extraction_metrics.csv", index=False)

# Create visual comparison
if visuals:
    fig, axes = plt.subplots(len(visuals), 3, figsize=(12, 4 * len(visuals)))

    if len(visuals) == 1:
        axes = np.array([axes])

    for idx, (image_id, original, mask, resized) in enumerate(visuals):
        axes[idx, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[idx, 0].set_title(f"{image_id} - Original")

        axes[idx, 1].imshow(mask, cmap="gray")
        axes[idx, 1].set_title("Detected ROI Mask")

        axes[idx, 2].imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        axes[idx, 2].set_title("ROI Crop + Resize")

        for ax in axes[idx]:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "roi_visual_comparison.png", dpi=150)
    plt.close()

print("\n" + "=" * 60)
print("ROI EXTRACTION SUMMARY")
print("=" * 60)
print(f"Images processed: {len(results)}/{len(sample)}")

if not results.empty:
    print("\nCrop area ratio:")
    print(results["crop_area_ratio"].describe().round(4))

    print("\nROI mask ratio:")
    print(results["roi_mask_ratio"].describe().round(4))

    print("\nOutput files:")
    print(OUT_DIR)
    print("roi_extraction_metrics.csv")
    print("roi_visual_comparison.png")

    valid = (
        len(results) == len(sample)
        and results["status"].eq("PASSED").all()
        and results["resized_path"].map(lambda p: Path(p).exists()).all()
    )
    print("\nVALIDATION:", "PASSED" if valid else "CHECK REQUIRED")
else:
    print("\nVALIDATION: FAILED - No images were processed")
