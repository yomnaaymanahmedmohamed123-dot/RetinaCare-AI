
from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent

BASE = PROJECT_DIR / "Image_Processing" / "results" / "processed"

EXPECTED = {
    "train": 2930,
    "validation": 366,
    "test": 366,
}

MODES = ["resized", "clahe"]

print("=" * 60)
print("APTOS 2019 - STRICT BASELINE VALIDATION")
print("=" * 60)

all_passed = True

for split, expected_count in EXPECTED.items():

    for mode in MODES:

        folder = BASE / split / mode

        if not folder.is_dir():
            raise FileNotFoundError(
                f"Missing directory: {folder}"
            )

        files = sorted(folder.glob("*.png"))

        count = len(files)

        checks = {
            "correct_count": count == expected_count,
            "non_empty": count > 0,
        }

        invalid_images = []

        for path in files:

            try:
                with Image.open(path) as img:

                    image = np.asarray(
                        img.convert("RGB")
                    )

                    if image.shape != (224, 224, 3):
                        invalid_images.append(path.name)

                    if image.dtype != np.uint8:
                        invalid_images.append(path.name)

            except Exception:
                invalid_images.append(path.name)

        checks["valid_images"] = len(invalid_images) == 0

        passed = all(checks.values())

        all_passed = all_passed and passed

        print(
            f"\n{split}/{mode}: "
            f"{count}/{expected_count}"
        )

        print("Checks:", checks)
        print("Status:", "PASSED" if passed else "FAILED")

        if invalid_images:
            print("Invalid images:", invalid_images[:5])

print("\n" + "=" * 60)

print(
    "FINAL STATUS:",
    "PASSED" if all_passed else "FAILED"
)

print("=" * 60)

if not all_passed:
    raise SystemExit("Baseline validation failed.")
