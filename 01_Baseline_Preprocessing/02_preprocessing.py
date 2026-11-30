
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


# ============================================================
# APTOS 2019 - IMAGE PREPROCESSING
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = Path(
    r"C:\Users\COMPU MART\.cache\kagglehub\datasets\mariaherrerot\aptos2019\versions\3"
)

RESULTS_DIR = PROJECT_DIR / "Image_Processing" / "results"

TARGET_SIZE = (224, 224)

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

SPLITS = {
    "train": {
        "csv": "train_1.csv",
        "folder": "train_images",
    },
    "validation": {
        "csv": "valid.csv",
        "folder": "val_images",
    },
    "test": {
        "csv": "test.csv",
        "folder": "test_images",
    },
}


def build_image_index(split_folder):
    """Index all PNG images recursively by filename stem."""

    image_index = {}

    for path in split_folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in {
            ".png", ".jpg", ".jpeg"
        }:
            image_index[path.stem] = path

    return image_index


def resize_with_padding(image):
    """Resize while preserving aspect ratio and add padding."""

    target_width, target_height = TARGET_SIZE

    image = Image.fromarray(image).convert("RGB")

    image.thumbnail(
        TARGET_SIZE,
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "RGB",
        TARGET_SIZE,
        (0, 0, 0)
    )

    x_offset = (target_width - image.width) // 2
    y_offset = (target_height - image.height) // 2

    canvas.paste(image, (x_offset, y_offset))

    return np.array(canvas)


def apply_clahe(rgb_image):
    """Apply CLAHE to the L channel in LAB color space."""

    lab_image = cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2LAB
    )

    l_channel, a_channel, b_channel = cv2.split(
        lab_image
    )

    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_GRID_SIZE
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


def normalize_image(image):
    """Convert pixel values from 0-255 to 0-1."""

    return image.astype(np.float32) / 255.0


def create_comparison(original, enhanced, output_path):
    """Save original vs CLAHE comparison."""

    comparison = np.concatenate(
        [original, enhanced],
        axis=1
    )

    Image.fromarray(comparison).save(output_path)


def process_split(split_name, config, image_index, limit=None):

    print(f"\n{'=' * 55}")
    print(f"PROCESSING: {split_name.upper()}")
    print("=" * 55)

    csv_path = DATASET_DIR / config["csv"]

    dataframe = pd.read_csv(csv_path)

    if limit is not None:
        dataframe = dataframe.head(limit)

    output_base = RESULTS_DIR / "processed" / split_name

    resized_dir = output_base / "resized"
    clahe_dir = output_base / "clahe"

    resized_dir.mkdir(parents=True, exist_ok=True)
    clahe_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "split": split_name,
        "processed_images": 0,
        "missing_images": [],
        "failed_images": [],
        "image_size": list(TARGET_SIZE),
        "color_mode": "RGB",
        "normalization_range": [0.0, 1.0],
        "clahe_clip_limit": CLAHE_CLIP_LIMIT,
        "clahe_tile_grid_size": list(
            CLAHE_TILE_GRID_SIZE
        ),
    }

    comparison_done = False

    for _, row in dataframe.iterrows():

        image_id = str(row["id_code"])

        image_path = image_index.get(image_id)

        if image_path is None:
            stats["missing_images"].append(image_id)
            continue

        try:
            with Image.open(image_path) as source:
                original = np.array(
                    source.convert("RGB")
                )

            resized = resize_with_padding(original)

            enhanced = apply_clahe(resized)

            # Verify normalization without storing
            # floating-point copies on disk.
            normalized = normalize_image(resized)

            assert normalized.min() >= 0.0
            assert normalized.max() <= 1.0

            assert resized.shape == (224, 224, 3)
            assert enhanced.shape == (224, 224, 3)

            Image.fromarray(resized).save(
                resized_dir / f"{image_id}.png"
            )

            Image.fromarray(enhanced).save(
                clahe_dir / f"{image_id}.png"
            )

            if not comparison_done:
                comparison_path = (
                    RESULTS_DIR /
                    f"{split_name}_original_vs_clahe.png"
                )

                create_comparison(
                    resized,
                    enhanced,
                    comparison_path
                )

                comparison_done = True

            stats["processed_images"] += 1

        except Exception as error:
            stats["failed_images"].append({
                "image_id": image_id,
                "error": str(error)
            })

    print("Processed:", stats["processed_images"])
    print("Missing:", len(stats["missing_images"]))
    print("Failed:", len(stats["failed_images"]))

    return stats


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of images per split"
    )

    args = parser.parse_args()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 55)
    print("APTOS 2019 - PREPROCESSING PIPELINE")
    print("=" * 55)

    all_results = {}

    for split_name, config in SPLITS.items():

        split_folder = DATASET_DIR / config["folder"]

        if not split_folder.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {split_folder}"
            )

        image_index = build_image_index(split_folder)

        print(
            f"\nAvailable {split_name} images:",
            len(image_index)
        )

        result = process_split(
            split_name,
            config,
            image_index,
            args.limit
        )

        all_results[split_name] = result

    summary_path = RESULTS_DIR / "preprocessing_summary.json"

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4
        )

    print("\n" + "=" * 55)
    print("PREPROCESSING COMPLETED")
    print("=" * 55)

    print(
        "Summary saved to:",
        summary_path
    )


if __name__ == "__main__":
    main()
