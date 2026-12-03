from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
DATASET = Path(
    r"C:\Users\COMPU MART\.cache\kagglehub\datasets\mariaherrerot\aptos2019\versions\3"
)
RESULTS = PROJECT / "Image_Processing" / "results"
PROCESSED = RESULTS / "processed"

SPLITS = {
    "train": ("train_1.csv", "train_images"),
    "validation": ("valid.csv", "val_images"),
    "test": ("test.csv", "test_images"),
}

report = {}
all_ids = {}
issues = []

print("=" * 65)
print("APTOS 2019 - FINAL DATASET AUDIT")
print("=" * 65)

for split, (csv_name, original_folder) in SPLITS.items():

    print(f"\n--- {split.upper()} ---")

    csv_path = DATASET / csv_name
    original_dir = DATASET / original_folder

    if not csv_path.exists() or not original_dir.exists():
        issues.append(f"{split}: Missing source CSV or folder")
        continue

    df = pd.read_csv(csv_path)

    if "id_code" not in df.columns:
        issues.append(f"{split}: Missing id_code column")
        continue

    ids = df["id_code"].astype(str).str.strip().tolist()
    unique_ids = set(ids)

    all_ids[split] = unique_ids

    original_index = {
        p.stem: p
        for p in original_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in
        {".png", ".jpg", ".jpeg"}
    }

    missing_original = unique_ids - set(original_index)

    split_report = {
        "csv_rows": len(df),
        "unique_ids": len(unique_ids),
        "duplicate_csv_ids": len(ids) - len(unique_ids),
        "original_images_found": len(unique_ids & set(original_index)),
        "missing_original_images": sorted(missing_original),
        "classes": {},
        "processed": {}
    }

    if "diagnosis" in df.columns:
        split_report["classes"] = {
            str(k): int(v)
            for k, v in df["diagnosis"].value_counts().sort_index().items()
        }

    for mode in ["resized", "clahe"]:

        folder = PROCESSED / split / mode

        files = {
            p.stem: p
            for p in folder.glob("*.png")
        } if folder.exists() else {}

        file_ids = set(files)

        missing = unique_ids - file_ids
        extra = file_ids - unique_ids

        invalid = []
        tested = 0

        for image_id, path in files.items():

            try:
                with Image.open(path) as img:

                    if img.size != (224, 224):
                        invalid.append(image_id)
                        continue

                    if img.mode != "RGB":
                        invalid.append(image_id)
                        continue

                    arr = np.asarray(img)

                    if arr.dtype != np.uint8:
                        invalid.append(image_id)
                        continue

                    if arr.min() < 0 or arr.max() > 255:
                        invalid.append(image_id)
                        continue

                tested += 1

            except Exception:
                invalid.append(image_id)

        mode_ok = (
            not missing and not extra and not invalid
            and len(files) == len(unique_ids)
        )

        split_report["processed"][mode] = {
            "file_count": len(files),
            "missing_count": len(missing),
            "extra_count": len(extra),
            "invalid_count": len(invalid),
            "valid_images_tested": tested,
            "status": "PASSED" if mode_ok else "FAILED"
        }

        if not mode_ok:
            issues.append(f"{split}/{mode}: Integrity check failed")

        print(
            f"{mode}: {len(files)} files | "
            f"Missing: {len(missing)} | "
            f"Extra: {len(extra)} | "
            f"Invalid: {len(invalid)}"
        )

    report[split] = split_report

    if missing_original:
        issues.append(f"{split}: Original images missing")

# Check split overlap
overlap = {}

names = list(all_ids)

for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]
        common = all_ids[a] & all_ids[b]
        overlap[f"{a}_vs_{b}"] = len(common)

        if common:
            issues.append(f"Data leakage: {a} vs {b}")

report["split_overlap"] = overlap
report["overall_status"] = "PASSED" if not issues else "FAILED"
report["issues"] = issues

output = RESULTS / "final_dataset_audit.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 65)
print("FINAL AUDIT RESULT:", report["overall_status"])
print("Split overlap:", overlap)
print("Issues:", len(issues))
print("Report:", output)
print("=" * 65)

if issues:
    for issue in issues:
        print("CHECK:", issue)
