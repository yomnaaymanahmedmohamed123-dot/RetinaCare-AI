import pandas as pd
from pathlib import Path

p = Path("Image_Processing/results/comparison/paired_image_comparison.csv")
df = pd.read_csv(p)

resized = df["white_pixel_ratio_resized"]
clahe = df["white_pixel_ratio_clahe"]
change = df["white_pixel_ratio_percent_change"]

zero_resized = resized == 0

print("=" * 55)
print("WHITE PIXEL RATIO - NaN DIAGNOSIS")
print("=" * 55)

print("\nTotal images:", len(df))
print("NaN percentage changes:", change.isna().sum())
print("Resized values equal to zero:", zero_resized.sum())
print("NaN with zero resized value:", (change.isna() & zero_resized).sum())
print("NaN with non-zero resized value:", (change.isna() & ~zero_resized).sum())

print("\nCLAHE values for zero resized values:")
print(clahe[zero_resized].describe())

print("\nSample rows where resized value is zero:")
print(
    df.loc[zero_resized,
           ["image_id", "white_pixel_ratio_resized",
            "white_pixel_ratio_clahe",
            "white_pixel_ratio_percent_change"]].head(10)
)
