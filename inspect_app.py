from pathlib import Path
import json

files = [
    Path("Web_App/app.py"),
    Path("Web_App/requirements.txt"),
    Path("Model/experiments/best_model_info.json"),
    Path("Model/experiments/test_evaluated.json"),
    Path("Model/experiments/final_test_evaluation/test_classification_report.txt"),
]

for p in files:
    print("\n" + "=" * 70)
    print("FILE:", p, "| EXISTS:", p.exists())
    if not p.exists():
        continue

    if p.suffix == ".json":
        print(json.dumps(json.loads(p.read_text(encoding="utf-8")), indent=2))
    else:
        print(p.read_text(encoding="utf-8", errors="replace"))

model = Path("Model/experiments/e4_resized_ft50.keras")
print("\n" + "=" * 70)
print("FINAL CHECKPOINT:", model)
print("EXISTS:", model.exists())
if model.exists():
    print("SIZE MB:", round(model.stat().st_size / (1024 * 1024), 2))
