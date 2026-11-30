import pandas as pd
from pathlib import Path

p = Path("Image_Processing/results/quality_control/image_quality_metrics.csv")
df = pd.read_csv(p)

print("=" * 55)
print("PAIRING DIAGNOSTICS")
print("=" * 55)

print("\nRows per mode:")
print(df.groupby(["split", "mode"]).size())

print("\nUnique images per mode:")
print(df.groupby("mode")["image_id"].nunique())

print("\nDuplicate image records:")
print(df.duplicated(["split", "image_id", "mode"]).sum())

print("\nMissing values:")
print(df.isna().sum())

counts = df.groupby(
    ["split", "image_id", "diagnosis"]
)["mode"].nunique()

print("\nImages with incomplete pairs:")
print(counts.value_counts())

print("\nIncomplete examples:")
print(counts[counts != 2].head(15))

print("\nDiagnosis distribution:")
print(df.groupby(["split", "mode", "diagnosis"]).size())
