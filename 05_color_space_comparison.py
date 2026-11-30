from pathlib import Path
import csv
import random

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_DIR / "Image_Processing" / "results" / "processed" / "train" / "resized"
OUTPUT_DIR = PROJECT_DIR / "Image_Processing" / "results" / "experiments" / "color_spaces"

SAMPLE_SIZE = 12
RANDOM_SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(INPUT_DIR.glob("*.png"))

if not files:
    raise FileNotFoundError(f"No images found in: {INPUT_DIR}")

random.seed(RANDOM_SEED)
selected = random.sample(files, min(SAMPLE_SIZE, len(files)))

records = []
histograms = {
    "RGB_Luminance": np.zeros(256, dtype=np.float64),
    "LAB_L": np.zeros(256, dtype=np.float64),
    "HSV_V": np.zeros(256, dtype=np.float64),
    "Green": np.zeros(256, dtype=np.float64),
}

fig, axes = plt.subplots(len(selected), 4, figsize=(14, 3 * len(selected)))

if len(selected) == 1:
    axes = np.array([axes])

for index, path in enumerate(selected):

    rgb = np.asarray(Image.open(path).convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    luminance = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lab_l = lab[:, :, 0]
    hsv_v = hsv[:, :, 2]
    green = rgb[:, :, 1]

    channels = {
        "RGB_Luminance": luminance,
        "LAB_L": lab_l,
        "HSV_V": hsv_v,
        "Green": green,
    }

    for name, channel in channels.items():

        histograms[name] += np.histogram(
            channel, bins=256, range=(0, 256)
        )[0]

        records.append({
            "image_id": path.stem,
            "representation": name,
            "mean": float(np.mean(channel)),
            "std": float(np.std(channel)),
            "min": int(channel.min()),
            "max": int(channel.max()),
            "p05": float(np.percentile(channel, 5)),
            "p50": float(np.percentile(channel, 50)),
            "p95": float(np.percentile(channel, 95)),
        })

    displays = [
        (rgb, "RGB"),
        (lab_l, "LAB - L"),
        (hsv_v, "HSV - V"),
        (green, "Green Channel"),
    ]

    for col, (image, title) in enumerate(displays):
        ax = axes[index, col]

        if image.ndim == 2:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(image)

        ax.set_title(title)
        ax.axis("off")

    print(f"Processed: {path.stem}")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "color_space_comparison.png",
    dpi=180,
    bbox_inches="tight"
)
plt.close()

csv_path = OUTPUT_DIR / "color_space_statistics.csv"

with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

plt.figure(figsize=(11, 6))

for name, histogram in histograms.items():
    normalized_hist = histogram / max(histogram.sum(), 1)
    plt.plot(normalized_hist, label=name)

plt.title("Intensity Distribution - Color Space Comparison")
plt.xlabel("Intensity")
plt.ylabel("Normalized Frequency")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "color_space_histograms.png", dpi=180)
plt.close()

print("\n" + "=" * 55)
print("COLOR SPACE COMPARISON COMPLETED")
print("=" * 55)
print("Images tested:", len(selected))
print("Statistics rows:", len(records))
print("Output directory:", OUTPUT_DIR)
print("Comparison:", OUTPUT_DIR / "color_space_comparison.png")
print("Histograms:", OUTPUT_DIR / "color_space_histograms.png")
print("CSV:", csv_path)
