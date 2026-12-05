import json
from pathlib import Path

p = Path("Model/final Input_Pipline_and_training_Models_By_Seif_Tamer_fixed_v3.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))

keywords = [
    "class_indices", "class_names", "class_names",
    "image_dataset_from_directory", "rescale",
    "preprocess_input", "rescaling", "224",
    "label_mode", "Categorical"
]

for i, cell in enumerate(nb["cells"]):
    source = "".join(cell.get("source", []))
    if any(k.lower() in source.lower() for k in keywords):
        print(f"\n===== CELL {i} =====")
        print(source[:5000])

print("\n===== MODEL FILES =====")
for f in Path("Model").rglob("*"):
    if f.is_file():
        print(f, f.stat().st_size)

print("\n===== APP REQUIREMENTS =====")
print(Path("Web_App/requirements.txt").read_text())

