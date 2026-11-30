from pathlib import Path
from PIL import Image
import numpy as np
import json

base = Path("Image_Processing/results/processed")
expected = {
    "train": 2930,
    "validation": 366,
    "test": 366
}

report = {}
overall_pass = True

for split, expected_count in expected.items():
    print(f"\n========== {split.upper()} ==========")

    folders = {
        mode: base / split / mode
        for mode in ["resized", "clahe"]
    }

    files = {
        mode: {p.stem: p for p in folder.glob("*.png")}
        if folder.exists() else {}
        for mode, folder in folders.items()
    }

    resized_ids = set(files["resized"])
    clahe_ids = set(files["clahe"])

    split_report = {
        "expected": expected_count,
        "resized_count": len(resized_ids),
        "clahe_count": len(clahe_ids),
        "matching_ids": resized_ids == clahe_ids,
        "resized_valid": 0,
        "clahe_valid": 0,
        "errors": []
    }

    if len(resized_ids) != expected_count:
        split_report["errors"].append("Resized count mismatch")

    if len(clahe_ids) != expected_count:
        split_report["errors"].append("CLAHE count mismatch")

    if resized_ids != clahe_ids:
        split_report["errors"].append("Image IDs mismatch")

    for mode in ["resized", "clahe"]:
        for image_id, path in files[mode].items():
            try:
                with Image.open(path) as img:
                    img.load()
                    rgb = img.convert("RGB")
                    arr = np.asarray(rgb)

                assert arr.shape == (224, 224, 3)

                normalized = arr.astype(np.float32) / 255.0

                assert normalized.dtype == np.float32
                assert np.isfinite(normalized).all()
                assert normalized.min() >= 0
                assert normalized.max() <= 1

                split_report[f"{mode}_valid"] += 1

            except Exception as e:
                split_report["errors"].append(
                    f"{mode}/{image_id}: {str(e)}"
                )

    passed = (
        len(split_report["errors"]) == 0
        and split_report["resized_valid"] == expected_count
        and split_report["clahe_valid"] == expected_count
    )

    split_report["status"] = "PASS" if passed else "FAIL"
    overall_pass = overall_pass and passed

    print("Resized:", split_report["resized_count"])
    print("CLAHE:", split_report["clahe_count"])
    print("Matching IDs:", split_report["matching_ids"])
    print("Resized valid:", split_report["resized_valid"])
    print("CLAHE valid:", split_report["clahe_valid"])
    print("Status:", split_report["status"])

    report[split] = split_report

report["overall_status"] = "PASS" if overall_pass else "FAIL"

output = Path("Image_Processing/results/final_preprocessing_audit.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=4), encoding="utf-8")

print("\n========== FINAL AUDIT ==========")
print("STATUS:", report["overall_status"])
print("Saved:", output)
