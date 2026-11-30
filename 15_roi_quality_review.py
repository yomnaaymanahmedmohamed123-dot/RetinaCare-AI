from pathlib import Path
import cv2
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("Image_Processing/results/experiments/retinal_roi")
CSV = BASE / "roi_extraction_metrics.csv"

ORIGINAL_DIR = Path(
    r"C:\Users\COMPU MART\.cache\kagglehub\datasets\mariaherrerot\aptos2019\versions\3\train_images"
)

df = pd.read_csv(CSV)

flagged = df[
    (df["crop_area_ratio"] < 0.70) |
    (df["roi_mask_ratio"] < 0.55)
].copy()

if flagged.empty:
    print("No flagged cases.")
    raise SystemExit(0)

image_index = {
    p.stem: p
    for p in ORIGINAL_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
}

fig, axes = plt.subplots(
    len(flagged), 4,
    figsize=(16, 4 * len(flagged))
)

if len(flagged) == 1:
    axes = [axes]

for ax_row, row in zip(axes, flagged.itertuples(index=False)):
    image_id = str(row.image_id)

    original_path = image_index.get(image_id)
    if original_path is None:
        print("Original not found:", image_id)
        continue

    original = cv2.imread(str(original_path))
    crop = cv2.imread(str(row.crop_path))
    resized = cv2.imread(str(row.resized_path))

    if original is None or crop is None or resized is None:
        print("Read error:", image_id)
        continue

    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    mask = (gray > 10).astype("uint8") * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxed = original.copy()

    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        margin = int(0.02 * max(w, h))
        x1, y1 = max(0, x-margin), max(0, y-margin)
        x2 = min(original.shape[1], x+w+margin)
        y2 = min(original.shape[0], y+h+margin)
        cv2.rectangle(boxed, (x1,y1), (x2,y2), (0,255,0), 8)

    images = [
        cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    ]

    titles = [
        f"{image_id}\nOriginal",
        "Detected bounding box",
        f"Crop ({row.crop_area_ratio:.1%})",
        "224 x 224"
    ]

    for ax, img, title in zip(ax_row, images, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

plt.tight_layout()

out = BASE / "roi_flagged_cases_review.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
plt.close()

flagged.to_csv(BASE / "roi_flagged_cases.csv", index=False)

print("Flagged images:", len(flagged))
print("Saved:", out)
print("Saved: roi_flagged_cases.csv")
