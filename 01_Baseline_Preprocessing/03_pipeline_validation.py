import json
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "Image_Processing" / "results"
PROCESSED_DIR = RESULTS_DIR / "processed"

SPLITS = ["train", "validation", "test"]
EXPECTED_COUNTS = {
    "train": 2930,
    "validation": 366,
    "test": 366
}

def validate_image(path):
    with Image.open(path) as img:
        image = np.array(img.convert("RGB"))

    assert image.shape == (224, 224, 3), (
        f"Wrong shape: {image.shape}"
    )
    assert image.dtype == np.uint8
    assert image.min() >= 0 and image.max() <= 255

    normalized = image.astype(np.float32) / 255.0

    assert normalized.shape == (224, 224, 3)
    assert normalized.dtype == np.float32
    assert normalized.min() >= 0.0
    assert normalized.max() <= 1.0

    return {
        "shape": list(image.shape),
        "dtype": str(image.dtype),
        "normalized_dtype": str(normalized.dtype),
        "normalized_min": float(normalized.min()),
        "normalized_max": float(normalized.max())
    }


def main():
    print("=" * 55)
    print("APTOS 2019 - PIPELINE VALIDATION")
    print("=" * 55)

    all_results = {}

    for split in SPLITS:
        print(f"\n--- {split.upper()} ---")

        resized_dir = PROCESSED_DIR / split / "resized"
        clahe_dir = PROCESSED_DIR / split / "clahe"

        resized_files = list(resized_dir.glob("*.png"))
        clahe_files = list(clahe_dir.glob("*.png"))

        resized_ids = {p.stem for p in resized_files}
        clahe_ids = {p.stem for p in clahe_files}

        assert len(resized_files) == EXPECTED_COUNTS[split]
        assert len(clahe_files) == EXPECTED_COUNTS[split]
        assert resized_ids == clahe_ids

        sample_ids = sorted(resized_ids)[:10]

        for image_id in sample_ids:
            validate_image(resized_dir / f"{image_id}.png")
            validate_image(clahe_dir / f"{image_id}.png")

        all_results[split] = {
            "resized_count": len(resized_files),
            "clahe_count": len(clahe_files),
            "matching_ids": len(resized_ids & clahe_ids),
            "sample_images_tested": len(sample_ids),
            "status": "PASSED"
        }

        print("Resized:", len(resized_files))
        print("CLAHE:", len(clahe_files))
        print("Sample images tested:", len(sample_ids))
        print("Status: PASSED")

    output_path = RESULTS_DIR / "pipeline_validation.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4)

    print("\n" + "=" * 55)
    print("ALL PIPELINE CHECKS PASSED")
    print("Validation report:", output_path)
    print("=" * 55)


if __name__ == "__main__":
    main()
