# Diabetic Retinopathy - Image Processing

## Project
APTOS 2019 Diabetic Retinopathy Classification.

## Responsible
Youmna - Image Analysis and Preprocessing.

## Main Files
- 01_image_analysis.py
- 02_preprocessing.py
- 03_pipeline_validation.py
- app.py
- image_analysis_report.md
- preprocessing_report.md
- preprocessing_design.md
- day3_decisions_record.md
- preprocessing_summary.json
- pipeline_validation.json

## Processing
- RGB conversion
- Resize to 224x224
- Aspect ratio preservation with padding
- Pixel normalization function: [0,255] to [0,1]
- CLAHE in LAB color space

## Results
- Train: 2930 images
- Validation: 366 images
- Test: 366 images
- Total: 3662 images
- Missing: 0
- Failed: 0

## Validation
All three dataset splits passed pipeline validation.

## Run Dashboard
pip install streamlit
streamlit run Image_Processing/app.py

## Note
Final model input selection and normalization integration
must be confirmed with the model developer.



Image preprocessing Result : https://drive.google.com/drive/folders/1gdBnS679IOUlUMOqwhqsh4Z77DirXxzA?usp=drive_link
