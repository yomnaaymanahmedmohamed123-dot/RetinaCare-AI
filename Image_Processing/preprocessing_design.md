# Preprocessing Design - APTOS 2019

## Dataset
APTOS 2019 Blindness Detection.
Total: 3662 RGB images.

## Pipeline

1. Load image from the existing dataset split.
2. Convert image to RGB.
3. Resize to 224 x 224 while preserving aspect ratio.
4. Apply black padding where necessary.
5. Apply CLAHE in LAB color space to the L channel.
6. Normalize pixel values to [0,1] when preparing model inputs.
7. Validate image dimensions and numerical ranges.

## CLAHE Configuration
- Clip limit: 2.0
- Tile grid: 8 x 8

## Output Organization

results/processed/
    train/
        resized/
        clahe/
    validation/
        resized/
        clahe/
    test/
        resized/
        clahe/

## Important Rules
- Keep existing dataset splits unchanged.
- Do not apply data augmentation to validation or test.
- Keep original images unchanged.
- Compare resized and CLAHE-enhanced images.
- Keep test data separate for final evaluation.

## Pending Integration
Confirm model input format with Seif.
