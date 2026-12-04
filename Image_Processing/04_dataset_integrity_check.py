from pathlib import Path
from collections import Counter
import json
import pandas as pd
from PIL import Image, UnidentifiedImageError

DATASET = Path(
    r"C:\Users\COMPU MART\.cache\kagglehub\datasets\mariaherrerot\aptos2019\versions\3"
)

OUTPUT = Path(__file__).resolve().parent / "results"
OUTPUT.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train": ("train_images", "train_1.csv", 2930),
    "validation": ("val_images", "valid.csv", 366),
    "test": ("test_images", "test.csv", 366),
}

EXTENSIONS = {".png", ".jpg", ".jpeg"}
report = {"dataset": "APTOS 2019", "splits": {}, "passed": False}
all_passed = True

for name, (folder_name, csv_name, expected) in SPLITS.items():
    print(f"\n--- {name.upper()} ---")

    folder = DATASET / folder_name
    csv_path = DATASET / csv_name

    if not folder.is_dir() or not csv_path.is_file():
        raise FileNotFoundError(f"Missing folder or CSV for {name}")

    df = pd.read_csv(csv_path)

    if not {"id_code", "diagnosis"}.issubset(df.columns):
        raise ValueError(f"Invalid CSV columns: {csv_name}")

    csv_ids = df["id_code"].astype(str).str.strip()
    image_files = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]

    image_ids = [p.stem for p in image_files]

    csv_duplicates = sorted(
        csv_ids[csv_ids.duplicated()].unique().tolist()
    )

    image_counts = Counter(image_ids)
    image_duplicates = sorted(
        key for key, count in image_counts.items() if count > 1
    )

    csv_set = set(csv_ids)
    image_set = set(image_ids)

    missing = sorted(csv_set - image_set)
    extra = sorted(image_set - csv_set)

    corrupted = []

    for path in image_files:
        try:
            with Image.open(path) as img:
                img.verify()
        except (OSError, ValueError, UnidentifiedImageError) as error:
            corrupted.append({
                "file": path.name,
                "error": str(error)
            })

    checks = {
        "expected_count": len(df) == expected == len(image_files),
        "ids_match": not missing and not extra,
        "csv_ids_unique": not csv_duplicates,
        "image_ids_unique": not image_duplicates,
        "images_valid": not corrupted,
        "diagnosis_labels_valid": bool(
            df["diagnosis"].notna().all()
            and df["diagnosis"].isin(range(5)).all()    
)
    }

    passed = all(checks.values())
    all_passed = all_passed and passed

    report["splits"][name] = {
        "csv_rows": len(df),
        "image_files": len(image_files),
        "expected_images": expected,
        "missing_ids": missing,
        "extra_ids": extra,
        "duplicate_csv_ids": csv_duplicates,
        "duplicate_image_ids": image_duplicates,
        "corrupted_images": corrupted,
        "checks": checks,
        "status": "PASSED" if passed else "FAILED"
    }

    print("CSV rows:", len(df))
    print("Image files:", len(image_files))
    print("Missing:", len(missing))
    print("Extra:", len(extra))
    print("Duplicate CSV IDs:", len(csv_duplicates))
    print("Duplicate image IDs:", len(image_duplicates))
    print("Corrupted:", len(corrupted))
    print("Checks:", checks)
    print("Status:", "PASSED" if passed else "FAILED")

report["passed"] = all_passed
report["total_images"] = sum(
    item["image_files"] for item in report["splits"].values()
)

output_file = OUTPUT / "dataset_integrity_report.json"

output_file.write_text(
    json.dumps(report, indent=4, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 55)
print("DATASET INTEGRITY:", "PASSED" if all_passed else "FAILED")
print("Report:", output_file)
print("=" * 55)

if not all_passed:
    raise SystemExit("Integrity checks failed. Review the JSON report.")
