# Day 3 - Preprocessing Decisions Record

## Dataset
APTOS 2019 - Five-class retinal fundus images.

## Decisions

1. Resize:
   Target dimensions: 224 x 224.

2. Aspect Ratio:
   Preserve the original aspect ratio and use padding.

3. Normalization:
   Convert pixel values from [0,255] to [0,1].

4. CLAHE:
   Apply CLAHE to the L channel in LAB color space.

5. CLAHE Parameters:
   Clip limit = 2.0
   Tile grid size = 8 x 8

6. Dataset Splits:
   Preserve the existing train, validation and test splits.

7. Evaluation:
   Compare original and CLAHE-enhanced images.

## Pending
- Confirm model input format with Seif.
- Complete normalized output integration.
- Test the final pipeline with the model.
