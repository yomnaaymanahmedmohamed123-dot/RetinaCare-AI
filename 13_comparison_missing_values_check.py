import pandas as pd
from pathlib import Path

p = Path("Image_Processing/results/comparison/paired_image_comparison.csv")

df = pd.read_csv(p)

print("=" * 55)
print("FINAL COMPARISON MISSING VALUES CHECK")
print("=" * 55)

missing = df.isna().sum()

print("\nColumns containing missing values:")
print(missing[missing > 0])

print("\nOriginal metric columns:")
original_cols = [
    c for c in df.columns
    if c.endswith("_resized") or c.endswith("_clahe")
]

print(df[original_cols].isna().sum())

print("\nTotal missing values:", df.isna().sum().sum())
