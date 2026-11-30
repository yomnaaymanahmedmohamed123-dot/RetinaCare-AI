# APTOS 2019 - Image Analysis Report

## 1. Dataset Overview
- Dataset: APTOS 2019 Blindness Detection
- Total images: 3662
- Train: 2930
- Validation: 366
- Test: 366
- Color mode: RGB

## 2. Image Integrity
- Valid images: 3662
- Corrupted images: 0
- Missing images: 0
- Extra images: 0

## 3. Image Dimensions
- Minimum width: 474
- Maximum width: 4288
- Minimum height: 358
- Maximum height: 2848
- Mean width: 2015.18
- Mean height: 1526.83
- Most common dimensions include 1050x1050.

## 4. Training Class Distribution
| Class | Images |
|---|---:|
| No DR | 1434 |
| Mild | 300 |
| Moderate | 808 |
| Severe | 154 |
| Proliferative DR | 234 |

## 5. Conclusion
All 3662 images were successfully inspected.
The dataset contains different image dimensions.
Resizing is required before model training.
The dataset is imbalanced across the five classes.
