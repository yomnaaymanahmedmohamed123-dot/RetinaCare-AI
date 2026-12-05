from pathlib import Path
import json

root = Path.cwd()

files = [
    Path("Web_App/app.py"),
    Path("Web_App/requirements.txt"),
    Path("Web_App/README.md"),
    Path("Model/README.md")
]

for path in files:
    print("\n" + "=" * 25 + f" {path} " + "=" * 25)
    if path.exists():
        print(path.read_text(encoding="utf-8", errors="replace")[:16000])
    else:
        print("FILE NOT FOUND")

notebook = Path("Model/final Input_Pipline_and_training_Models_By_Seif_Tamer_fixed_v3.ipynb")
print("\n" + "=" * 25 + " NOTEBOOK PREPROCESSING " + "=" * 25)

if notebook.exists():
    data = json.loads(notebook.read_text(encoding="utf-8"))
    keywords = [
        "224", "image_size", "preprocess_input", "rescale",
        "normaliz", "resized", "class_names", "load_img",
        "img_to_array", "rgb", "BGR", "EfficientNetB0"
    ]
    shown = 0
    for i, cell in enumerate(data.get("cells", [])):
        source = "".join(cell.get("source", []))
        if any(k.lower() in source.lower() for k in keywords):
            print(f"\n--- CELL {i} ({cell.get('cell_type')}) ---")
            print(source[:2500])
            shown += 1
            if shown >= 12:
                break
else:
    print("Notebook not found at expected path.")
