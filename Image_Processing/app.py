
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image


# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT = Path(__file__).resolve().parent.parent
BASE = PROJECT / "Image_Processing"
RESULTS = BASE / "results"
PROCESSED = RESULTS / "processed"

DATASET = Path(
    r"C:\Users\COMPU MART\.cache\kagglehub\datasets\mariaherrerot\aptos2019\versions\3"
)

SPLITS = {
    "Train": ("train", "train_1.csv", "train_images"),
    "Validation": ("validation", "valid.csv", "val_images"),
    "Test": ("test", "test.csv", "test_images"),
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# =========================================================
# 2. STREAMLIT CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RetinaCare AI - Image Processing",
    page_icon="👁️",
    layout="wide"
)

st.title("RetinaCare AI")
st.subheader("Image Processing & Preprocessing Dashboard")

st.caption(
    "APTOS 2019 | Dataset Analysis | Preprocessing | "
    "ROI | Quality Control | Enhancement"
)


# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

@st.cache_data
def load_json(path):
    path = Path(path)

    with open(path, encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


def get_image_files(folder):
    folder = Path(folder)

    if not folder.exists():
        return []

    return sorted(
        [
            p for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )


def get_image_index(folder):
    return {
        p.stem: str(p)
        for p in get_image_files(folder)
    }


def get_result_files(extension):
    if not RESULTS.exists():
        return []

    return sorted(
        RESULTS.rglob(f"*{extension}")
    )


def display_json_report(path):
    try:
        data = load_json(str(path))
        st.json(data)
    except Exception as error:
        st.error(f"Could not read report: {error}")


def display_report_status(path):
    if path.exists():
        st.success(f"Available: {path.name}")
    else:
        st.warning(f"Not available yet: {path.name}")


def show_image_gallery(folder, title, max_images=12):
    files = get_image_files(folder)

    st.subheader(title)

    if not files:
        st.info("No images are available in this folder yet.")
        return

    st.caption(f"Available images: {len(files)}")

    selected_files = files[:max_images]

    columns = st.columns(3)

    for index, image_path in enumerate(selected_files):
        with columns[index % 3]:
            st.image(
                str(image_path),
                caption=image_path.name,
                use_container_width=True
            )


# =========================================================
# 4. LOAD MAIN REPORTS
# =========================================================

analysis_path = RESULTS / "image_analysis.json"
summary_path = RESULTS / "preprocessing_summary.json"
validation_path = RESULTS / "pipeline_validation.json"

analysis = None
summary = None
validation = None

if analysis_path.exists():
    analysis = load_json(str(analysis_path))

if summary_path.exists():
    summary = load_json(str(summary_path))

if validation_path.exists():
    validation = load_json(str(validation_path))


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Overview",
        "Image Viewer",
        "Upload Image",
        "Pipeline Validation",
        "ROI Extraction",
        "Quality Control",
        "Enhancement & Filtering",
        "Adaptive Pipeline",
        "Experiments",
        "Reports & Files"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Youmna | Image Processing Team")


# =========================================================
# 6. OVERVIEW
# =========================================================

if page == "Overview":

    st.header("Dataset Overview")

    if analysis is None:
        st.warning("Dataset analysis report is not available.")
    else:
        total_images = analysis.get("total_images", 0)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Images", total_images)
        c2.metric("Train", 2930)
        c3.metric("Validation", 366)
        c4.metric("Test", 366)

        st.divider()

        st.header("Class Distribution")

        try:
            train_classes = (
                analysis["splits"]["train"]["class_distribution"]
            )

            class_df = pd.DataFrame(
                list(train_classes.items()),
                columns=["Class", "Images"]
            )

            st.bar_chart(
                class_df.set_index("Class")
            )

        except (KeyError, TypeError):
            st.info("Class distribution is unavailable.")

        st.header("Image Dimensions")

        try:
            dims = analysis["dimension_statistics"]

            a, b, c, d = st.columns(4)

            a.metric("Minimum Width", dims["minimum_width"])
            b.metric("Maximum Width", dims["maximum_width"])
            c.metric("Minimum Height", dims["minimum_height"])
            d.metric("Maximum Height", dims["maximum_height"])

        except (KeyError, TypeError):
            st.info("Dimension statistics are unavailable.")

    st.divider()

    st.header("Preprocessing Configuration")

    c1, c2, c3 = st.columns(3)

    c1.metric("Target Size", "224 x 224")
    c2.metric("Color Mode", "RGB")
    c3.metric("CLAHE Clip Limit", "2.0")

    st.write("CLAHE Tile Grid: 8 x 8")

    st.info(
        "This dashboard presents image processing results. "
        "It does not provide a medical diagnosis."
    )


# =========================================================
# 7. IMAGE VIEWER
# =========================================================

elif page == "Image Viewer":

    st.header("Original vs Processed Images")

    split_label = st.selectbox(
        "Dataset Split",
        list(SPLITS.keys())
    )

    split, csv_name, folder_name = SPLITS[split_label]

    csv_path = DATASET / csv_name
    original_folder = DATASET / folder_name

    if not csv_path.exists() or not original_folder.exists():
        st.error("Dataset path not found. Check DATASET configuration.")
        st.stop()

    df = load_csv(str(csv_path))
    image_index = get_image_index(str(original_folder))

    image_ids = sorted(
        image_id
        for image_id in df["id_code"].astype(str)
        if image_id in image_index
    )

    if not image_ids:
        st.warning("No matching images found.")
        st.stop()

    image_id = st.selectbox("Select Image ID", image_ids)

    original_path = image_index[image_id]

    resized_path = (
        PROCESSED / split / "resized" / f"{image_id}.png"
    )

    clahe_path = (
        PROCESSED / split / "clahe" / f"{image_id}.png"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Original")
        st.image(
            Image.open(original_path),
            use_container_width=True
        )

    with col2:
        st.subheader("Resized")

        if resized_path.exists():
            st.image(
                Image.open(resized_path),
                use_container_width=True
            )
        else:
            st.warning("Resized image unavailable.")

    with col3:
        st.subheader("CLAHE")

        if clahe_path.exists():
            st.image(
                Image.open(clahe_path),
                use_container_width=True
            )
        else:
            st.warning("CLAHE image unavailable.")

    row = df[df["id_code"].astype(str) == image_id].iloc[0]

    st.divider()

    st.write("Image ID:", image_id)
    st.write("Diagnosis Label:", int(row["diagnosis"]))
    st.write("Original Dimensions:", Image.open(original_path).size)
    st.write("Processed Dimensions:", "224 x 224")


# =========================================================
# 8. UPLOAD IMAGE
# =========================================================

elif page == "Upload Image":

    st.header("Upload Retinal Image")

    st.write(
        "Upload an image to explore the basic preprocessing pipeline."
    )

    uploaded_file = st.file_uploader(
        "Choose a retinal image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:

        try:
            original_image = Image.open(
                uploaded_file
            ).convert("RGB")

            original = np.array(original_image)

            target_size = (224, 224)

            resized_pil = Image.fromarray(original)

            resized_pil.thumbnail(
                target_size,
                Image.Resampling.LANCZOS
            )

            canvas = Image.new(
                "RGB",
                target_size,
                (0, 0, 0)
            )

            x = (224 - resized_pil.width) // 2
            y = (224 - resized_pil.height) // 2

            canvas.paste(resized_pil, (x, y))

            resized = np.array(canvas)

            lab = cv2.cvtColor(
                resized,
                cv2.COLOR_RGB2LAB
            )

            l, a, b = cv2.split(lab)

            clahe = cv2.createCLAHE(
                clipLimit=2.0,
                tileGridSize=(8, 8)
            )

            enhanced_l = clahe.apply(l)

            enhanced_lab = cv2.merge(
                (enhanced_l, a, b)
            )

            enhanced = cv2.cvtColor(
                enhanced_lab,
                cv2.COLOR_LAB2RGB
            )

            normalized = (
                resized.astype(np.float32) / 255.0
            )

            st.success("Basic preprocessing completed.")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.subheader("Original")
                st.image(original, use_container_width=True)

            with col2:
                st.subheader("Resized")
                st.image(resized, use_container_width=True)

            with col3:
                st.subheader("CLAHE")
                st.image(enhanced, use_container_width=True)

            st.divider()

            st.subheader("Image Information")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Original Size",
                f"{original.shape[1]} x {original.shape[0]}"
            )

            c2.metric(
                "Processed Size",
                "224 x 224"
            )

            c3.metric(
                "Normalization Range",
                "0 - 1"
            )

            st.write("Normalized dtype:", str(normalized.dtype))
            st.write("Normalized shape:", normalized.shape)

            st.info(
                "This feature demonstrates preprocessing only. "
                "It does not provide a medical diagnosis."
            )

        except Exception as error:
            st.error(f"Could not process image: {error}")


# =========================================================
# 9. PIPELINE VALIDATION
# =========================================================

elif page == "Pipeline Validation":

    st.header("Pipeline Validation Results")

    if validation is None:
        st.warning("Pipeline validation report is not available.")
    else:
        for split, result in validation.items():

            st.subheader(split.title())

            a, b, c = st.columns(3)

            a.metric(
                "Resized",
                result.get("resized_count", "N/A")
            )

            b.metric(
                "CLAHE",
                result.get("clahe_count", "N/A")
            )

            c.metric(
                "Matching IDs",
                str(result.get("matching_ids", "N/A"))
            )

            status = str(result.get("status", "Unknown"))

            if status.upper() in ["PASS", "PASSED"]:
                st.success(status)
            else:
                st.warning(status)

    st.divider()

    st.header("Preprocessing Summary")

    if summary is None:
        st.warning("Preprocessing summary is not available.")
    else:
        for split, result in summary.items():

            with st.expander(split.title()):

                st.write(
                    "Processed:",
                    result.get("processed_images", "N/A")
                )

                st.write(
                    "Missing:",
                    len(result.get("missing_images", []))
                )

                st.write(
                    "Failed:",
                    len(result.get("failed_images", []))
                )

                st.write(
                    "Image Size:",
                    result.get("image_size", "N/A")
                )

                st.write(
                    "Color Mode:",
                    result.get("color_mode", "N/A")
                )

                st.write(
                    "Normalization Range:",
                    result.get("normalization_range", "N/A")
                )

                st.write(
                    "CLAHE Clip Limit:",
                    result.get("clahe_clip_limit", "N/A")
                )

                st.write(
                    "CLAHE Tile Grid:",
                    result.get("clahe_tile_grid_size", "N/A")
                )

    st.divider()

    st.header("Additional Audit Reports")

    audit_names = [
        "final_dataset_audit.json",
        "final_preprocessing_audit.json",
        "dataset_integrity_report.json",
        "quality_control_report.json",
        "comparison_report.json"
    ]

    for report_name in audit_names:

        report_path = RESULTS / report_name

        with st.expander(report_name):

            if report_path.exists():
                display_json_report(report_path)
            else:
                st.info("This report is not available.")


# =========================================================
# 10. ROI EXTRACTION
# =========================================================

elif page == "ROI Extraction":

    st.header("Retinal Region of Interest (ROI)")

    st.write(
        "Explore available ROI extraction outputs, crops, "
        "and resized retinal regions."
    )

    roi_folder = RESULTS / "experiments" / "retinal_roi"

    if not roi_folder.exists():
        st.warning("ROI experiment folder is not available.")
    else:

        roi_crops = roi_folder / "crops"
        roi_resized = roi_folder / "resized"

        col1, col2 = st.columns(2)

        with col1:
            show_image_gallery(
                roi_crops,
                "ROI Crops"
            )

        with col2:
            show_image_gallery(
                roi_resized,
                "Resized ROI Images"
            )

        st.divider()

        st.subheader("ROI Result Files")

        roi_files = sorted(
            p for p in roi_folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in [".json", ".csv", ".md"]
        )

        if not roi_files:
            st.info("No ROI report files found.")
        else:
            selected_roi_file = st.selectbox(
                "Select ROI report",
                roi_files,
                format_func=lambda p: str(p.relative_to(roi_folder))
            )

            if selected_roi_file.suffix.lower() == ".json":
                display_json_report(selected_roi_file)

            elif selected_roi_file.suffix.lower() == ".csv":
                st.dataframe(
                    load_csv(str(selected_roi_file)),
                    use_container_width=True
                )

            else:
                st.text(selected_roi_file.read_text(encoding="utf-8"))


# =========================================================
# 11. QUALITY CONTROL
# =========================================================

elif page == "Quality Control":

    st.header("Image Quality Control")

    quality_report = RESULTS / "quality_control_report.json"

    if quality_report.exists():

        st.subheader("Quality Control Report")
        display_json_report(quality_report)

    else:
        st.warning("Quality control report is not available.")

    st.divider()

    advanced_folder = RESULTS / "quality_control" / "advanced"

    st.subheader("Advanced Quality Control Outputs")

    if advanced_folder.exists():

        files = sorted(
            p for p in advanced_folder.rglob("*")
            if p.is_file()
        )

        if files:
            for file in files:
                st.write(str(file.relative_to(RESULTS)))
        else:
            st.info("No advanced quality control files found.")

    else:
        st.info("Advanced quality control folder is not available.")


# =========================================================
# 12. ENHANCEMENT & FILTERING
# =========================================================

elif page == "Enhancement & Filtering":

    st.header("Image Enhancement & Filtering")

    experiments_folder = RESULTS / "experiments"

    report_files = [
        "enhancement_report.json",
        "filtering_report.json",
        "comparison_report.json"
    ]

    for report_name in report_files:

        report_path = experiments_folder / report_name

        with st.expander(report_name):

            if report_path.exists():
                display_json_report(report_path)
            else:
                st.info("This report is not available.")

    st.divider()

    st.header("Enhancement Experiment Images")

    show_image_gallery(
        experiments_folder / "enhancement",
        "Enhancement Samples"
    )

    st.divider()

    st.header("Filtering Experiment Images")

    show_image_gallery(
        experiments_folder / "filtering",
        "Filtering Samples"
    )


# =========================================================
# 13. ADAPTIVE PIPELINE
# =========================================================

elif page == "Adaptive Pipeline":

    st.header("Adaptive Preprocessing Pipeline")

    st.write(
        "Explore the available adaptive preprocessing experiment "
        "and its reported decisions."
    )

    adaptive_report = (
        RESULTS
        / "experiments"
        / "adaptive_pipeline_report.json"
    )

    if adaptive_report.exists():

        st.subheader("Adaptive Pipeline Report")
        display_json_report(adaptive_report)

    else:
        st.warning("Adaptive pipeline report is not available.")

    st.divider()

    adaptive_folder = (
        RESULTS
        / "experiments"
        / "adaptive_pipeline"
    )

    show_image_gallery(
        adaptive_folder,
        "Adaptive Pipeline Samples"
    )


# =========================================================
# 14. EXPERIMENTS
# =========================================================

elif page == "Experiments":

    st.header("Image Processing Experiments")

    experiment_folders = {
        "CLAHE Parameters": "clahe_parameters",
        "Color Spaces": "color_spaces",
        "Interpolation": "interpolation",
        "Filtering": "filtering",
        "Enhancement": "enhancement",
        "Adaptive Pipeline": "adaptive_pipeline",
        "Retinal ROI": "retinal_roi",
        "Sample Images": "sample"
    }

    for title, folder_name in experiment_folders.items():

        with st.expander(title):

            folder = RESULTS / "experiments" / folder_name

            if not folder.exists():
                st.info("Experiment folder is not available.")
                continue

            files = sorted(
                p for p in folder.rglob("*")
                if p.is_file()
            )

            if not files:
                st.info("No experiment outputs found.")
                continue

            st.write(f"Files found: {len(files)}")

            for file in files:

                if file.suffix.lower() in IMAGE_EXTENSIONS:
                    st.image(
                        str(file),
                        caption=file.name,
                        use_container_width=True
                    )

                elif file.suffix.lower() == ".csv":
                    st.write(file.name)

                    try:
                        st.dataframe(
                            load_csv(str(file)),
                            use_container_width=True
                        )
                    except Exception:
                        st.warning("Could not read CSV file.")

                elif file.suffix.lower() == ".json":
                    st.write(file.name)
                    display_json_report(file)

                else:
                    st.write(str(file.relative_to(RESULTS)))


# =========================================================
# 15. REPORTS & FILES
# =========================================================

elif page == "Reports & Files":

    st.header("Image Processing Reports & Files")

    st.subheader("JSON Reports")

    json_files = get_result_files(".json")

    if json_files:

        selected_json = st.selectbox(
            "Select JSON Report",
            json_files,
            format_func=lambda p: str(p.relative_to(RESULTS))
        )

        display_json_report(selected_json)

    else:
        st.info("No JSON reports found.")

    st.divider()

    st.subheader("CSV Reports")

    csv_files = get_result_files(".csv")

    if csv_files:

        selected_csv = st.selectbox(
            "Select CSV File",
            csv_files,
            format_func=lambda p: str(p.relative_to(RESULTS))
        )

        try:
            csv_df = load_csv(str(selected_csv))

            st.write("Rows:", len(csv_df))
            st.write("Columns:", len(csv_df.columns))

            st.dataframe(
                csv_df,
                use_container_width=True
            )

        except Exception as error:
            st.error(f"Could not read CSV: {error}")

    else:
        st.info("No CSV files found.")

    st.divider()

    st.subheader("Markdown Reports")

    markdown_files = get_result_files(".md")

    if markdown_files:

        selected_md = st.selectbox(
            "Select Markdown Report",
            markdown_files,
            format_func=lambda p: str(p.relative_to(RESULTS))
        )

        try:
            st.markdown(
                selected_md.read_text(encoding="utf-8")
            )
        except Exception as error:
            st.error(f"Could not read report: {error}")

    else:
        st.info("No Markdown reports found.")

    st.divider()

    st.subheader("Results Folder Summary")

    if RESULTS.exists():

        all_files = [
            p for p in RESULTS.rglob("*")
            if p.is_file()
        ]

        a, b, c = st.columns(3)

        a.metric("Total Files", len(all_files))

        b.metric(
            "Images",
            sum(
                p.suffix.lower() in IMAGE_EXTENSIONS
                for p in all_files
            )
        )

        c.metric(
            "Reports",
            sum(
                p.suffix.lower() in [".json", ".csv", ".md"]
                for p in all_files
            )
        )

    else:
        st.warning("Results folder not found.")


# =========================================================
# 16. FOOTER
# =========================================================

st.sidebar.divider()
st.sidebar.caption("RetinaCare AI | APTOS 2019")
st.sidebar.caption("Image Processing & Preprocessing")
