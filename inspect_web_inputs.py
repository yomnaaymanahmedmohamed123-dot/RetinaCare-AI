import os, json, zipfile, csv
from pathlib import Path

root = Path.cwd()
folders = ["Image_Processing", "Model", "Evaluation", "Web_App", "Dataset"]

print("\n========== 1. PROJECT FILES ==========")
for folder in folders:
    p = root / folder
    print(f"\n--- {folder} ---")
    if not p.exists():
        print("FOLDER NOT FOUND")
        continue
    files = [x for x in p.rglob("*") if x.is_file()]
    for f in files[:100]:
        print(f"{f.relative_to(root)} | {f.stat().st_size:,} bytes")
    if len(files) > 100:
        print(f"... plus {len(files)-100} more files")

print("\n========== 2. MODEL ZIP CONTENTS ==========")
model_dir = root / "Model"
for z in model_dir.glob("*.zip"):
    print(f"\n--- {z.name} ---")
    try:
        with zipfile.ZipFile(z) as archive:
            for item in archive.infolist()[:40]:
                print(f"{item.filename} | {item.file_size:,} bytes")
            if len(archive.infolist()) > 40:
                print("... more files inside ZIP")
    except Exception as e:
        print("ZIP ERROR:", e)

print("\n========== 3. TRAINING NOTEBOOK RELEVANT CELLS ==========")
keywords = [
    "preprocess", "clahe", "normalize", "resiz", "efficientnet",
    "gradcam", "grad-cam", "class_names", "class_indices",
    "APTOS_Best", "best_model", "save", "macro", "predict",
    "layer_name", "last_conv", "IMG_SIZE", "B3_IMG_SIZE"
]
for nb in model_dir.glob("*.ipynb"):
    print(f"\nNOTEBOOK: {nb.name}")
    try:
        data = json.loads(nb.read_text(encoding="utf-8"))
        found = 0
        for i, cell in enumerate(data.get("cells", [])):
            source = "".join(cell.get("source", []))
            if any(k.lower() in source.lower() for k in keywords):
                print(f"\n--- CELL {i} ({cell.get('cell_type')}) ---")
                print(source[:1800])
                found += 1
                if found >= 25:
                    print("\nReached 25 matching cells.")
                    break
        if not found:
            print("No matching cells found.")
    except Exception as e:
        print("NOTEBOOK ERROR:", e)

print("\n========== 4. EVALUATION CSV CONTENTS ==========")
eval_dir = root / "Evaluation"
for f in eval_dir.glob("*.csv"):
    print(f"\n--- {f.name} ---")
    try:
        with f.open("r", encoding="utf-8-sig", newline="") as file:
            rows = list(csv.reader(file))
        for row in rows[:22]:
            print(" | ".join(row))
        if len(rows) > 22:
            print(f"... {len(rows)-22} more rows")
    except Exception as e:
        print("CSV ERROR:", e)

print("\n========== INSPECTION FINISHED ==========")
