from io import BytesIO
from pathlib import Path
import json
import zipfile
import io
import base64

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import ImageDraw
import streamlit.components.v1 as components

# =========================================================
# RetinaCare AI - Streamlit application
# =========================================================
ROOT = Path(__file__).resolve().parents[1]
IMAGE_PROCESSING = ROOT / "Image_Processing"
RESULTS = IMAGE_PROCESSING / "results"
EVALUATION = ROOT / "Evaluation"
DATASET = ROOT / "Dataset"
MODEL_DIR = ROOT / "Model"

MODEL_PATH = MODEL_DIR / "experiments" / "e4_resized_ft50.keras"
MODEL_INFO = MODEL_DIR / "experiments" / "best_model_info.json"

# Must match APTOS 2019 label encoding (0..4) used during training and evaluation.
CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

st.set_page_config(
    page_title="RetinaCare AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.hero {
    padding: 1.8rem 2rem; border-radius: 18px;
    background: linear-gradient(120deg,#102a43 0%,#164e63 55%,#0f766e 100%);
    color: white; margin-bottom: 1.2rem;
}
.hero h1 {color:white; margin:0 0 .4rem 0;}
.hero p {color:#e0f2f1; margin:0;}
div[data-testid="stMetric"] {
    background: rgba(100,116,139,.08);
    padding: 12px 14px; border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# ------------------------- Helpers -------------------------
@st.cache_data(show_spinner=False)
def read_csv(path):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_files(folder, suffixes=None):
    folder = Path(folder)
    if not folder.exists():
        return []
    files = [p for p in folder.rglob("*") if p.is_file()]
    if suffixes:
        suffixes = {s.lower() for s in suffixes}
        files = [p for p in files if p.suffix.lower() in suffixes]
    return sorted(files)


def prepare_image(image):
    """Training-compatible preprocessing: RGB, aspect-preserving pad, 224x224, [0,1]."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    original_size = rgb.size
    resized = ImageOps.pad(
        rgb,
        (224, 224),
        method=Image.Resampling.LANCZOS,
        color=(0, 0, 0),
        centering=(0.5, 0.5),
    )
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return rgb, resized, arr, original_size


def generate_gradcam(model, arr, resized):
    """
    Run prediction and generate Grad-CAM from the nested EfficientNetB0
    feature maps using GradientTape while excluding black padding borders
    and extreme fundus rim artifacts.
    """
    base_model = model.get_layer("efficientnetb0")
    input_tensor = tf.convert_to_tensor(
        np.expand_dims(arr, axis=0),
        dtype=tf.float32,
    )

    with tf.GradientTape() as tape:
        conv_outputs = base_model(input_tensor, training=False)
        tape.watch(conv_outputs)

        x = conv_outputs
        for layer in model.layers:
            if layer.name in ("input_layer", "efficientnetb0"):
                continue
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            x = layer(x, training=False)

        predictions = x
        class_index = tf.argmax(predictions[0])
        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)
    if gradients is None:
        raise RuntimeError("Grad-CAM gradients are unavailable.")

    weights = tf.reduce_mean(gradients, axis=(1, 2))
    heatmap = tf.reduce_sum(
        conv_outputs[0] * weights[0],
        axis=-1,
    )
    heatmap = tf.maximum(heatmap, 0).numpy()

    # Resize and smooth
    heatmap = cv2.resize(
        heatmap,
        (resized.width, resized.height),
        interpolation=cv2.INTER_CUBIC,
    )
    heatmap = cv2.GaussianBlur(heatmap, (13, 13), 0)

    base = np.asarray(resized).astype(np.uint8)
    valid_mask = np.max(base, axis=-1) > 18
    # Slightly erode valid_mask to avoid bright/dark rim boundary artifacts
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inner_mask = cv2.erode(valid_mask.astype(np.uint8), erode_kernel) > 0
    norm_mask = inner_mask if np.any(inner_mask) else valid_mask

    if np.any(norm_mask):
        masked_vals = heatmap[norm_mask]
        min_val = np.min(masked_vals)
        max_val = np.max(masked_vals)
        if max_val > min_val:
            heatmap = (heatmap - min_val) / (max_val - min_val)
        else:
            heatmap = np.zeros_like(heatmap, dtype=np.float32)
        heatmap = np.where(valid_mask, heatmap, 0.0)
    else:
        heatmap = heatmap / (np.max(heatmap) + 1e-8)

    heatmap = np.clip(heatmap, 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * heatmap)

    colored = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET,
    )
    colored = cv2.cvtColor(
        colored,
        cv2.COLOR_BGR2RGB,
    )
    colored = np.where(valid_mask[..., None], colored, 0)

    overlay = cv2.addWeighted(
        base,
        0.65,
        colored,
        0.35,
        0,
    )

    probs = np.asarray(predictions[0], dtype=np.float32)
    if (
        np.any(probs < 0)
        or np.any(probs > 1)
        or not np.isclose(probs.sum(), 1.0, atol=1e-2)
    ):
        exp = np.exp(probs - np.max(probs))
        probs = exp / exp.sum()

    return probs, colored, overlay


def build_patient_report_pdf(
    image_name,
    predicted_class,
    confidence,
    probabilities,
    uploaded_pil_image,
    output_cards,
):
    """Build a multi-section PDF report containing text, probabilities, and images."""
    buf = BytesIO()
    with PdfPages(buf) as pdf:
        # Page 1: Summary & Class Probabilities + Uploaded Retinal Image
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig.patch.set_facecolor("white")

        ax_header = fig.add_axes([0.06, 0.89, 0.88, 0.08])
        ax_header.axis("off")
        ax_header.text(
            0.0, 0.65,
            "RETINACARE AI - PATIENT REPORT",
            fontsize=16, fontweight="bold", color="#102a43",
        )
        ax_header.text(
            0.0, 0.15,
            "Diabetic Retinopathy Research Prototype (APTOS 2019 · Five-Class)",
            fontsize=9.5, color="#475569",
        )

        ax_summary = fig.add_axes([0.06, 0.72, 0.50, 0.15])
        ax_summary.axis("off")
        summary_lines = [
            f"Image File: {image_name}",
            f"Predicted DR Grade: {predicted_class}",
            f"Model Confidence: {confidence * 100:.2f}%",
            "",
            "CLASS PROBABILITIES",
            "-------------------",
        ]
        for name in CLASS_NAMES:
            summary_lines.append(
                f"{name}: {probabilities.get(name, 0.0) * 100:.2f}%"
            )
        ax_summary.text(
            0.0, 0.95,
            "\n".join(summary_lines),
            va="top", ha="left", fontsize=9.5, family="monospace",
            color="#0f172a",
        )

        ax_img = fig.add_axes([0.60, 0.68, 0.34, 0.19])
        ax_img.axis("off")
        uploaded_rgb = ImageOps.exif_transpose(uploaded_pil_image).convert("RGB")
        ax_img.imshow(np.asarray(uploaded_rgb))
        ax_img.set_title("Uploaded Retinal Image", fontsize=9.5, pad=6)

        ax_chart = fig.add_axes([0.12, 0.23, 0.78, 0.36])
        ordered_names = sorted(
            CLASS_NAMES,
            key=lambda n: probabilities.get(n, 0.0),
            reverse=True,
        )
        ordered_vals = [probabilities.get(n, 0.0) * 100.0 for n in ordered_names]
        bars = ax_chart.barh(ordered_names[::-1], ordered_vals[::-1], color="#0f766e")
        ax_chart.set_xlim(0, max(100.0, max(ordered_vals) * 1.15 if ordered_vals else 100.0))
        ax_chart.set_xlabel("Probability (%)")
        ax_chart.set_title("Model Class Probabilities", fontsize=11, fontweight="bold", pad=10)
        ax_chart.grid(axis="x", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, ordered_vals[::-1]):
            ax_chart.text(
                val + 1.2,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}%",
                va="center", fontsize=8.5, color="#0f172a",
            )

        ax_disc = fig.add_axes([0.06, 0.06, 0.88, 0.11])
        ax_disc.axis("off")
        ax_disc.text(
            0.0, 0.75,
            "IMPORTANT: Research and educational use only. This system is not a medical device.",
            fontsize=9, fontweight="bold", color="#92400e",
        )
        ax_disc.text(
            0.0, 0.30,
            "Predictions must not be used for clinical diagnosis, screening, or treatment decisions.",
            fontsize=8.5, color="#78350f",
        )

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 2: Available Image Outputs (if any)
        if output_cards:
            fig2 = plt.figure(figsize=(8.27, 11.69), dpi=150)
            fig2.patch.set_facecolor("white")
            fig2.suptitle(
                "Available Image Analysis Outputs",
                fontsize=14, fontweight="bold", color="#102a43", y=0.95,
            )
            n_cards = len(output_cards)
            for idx_card, (label, img_data, is_mask) in enumerate(output_cards):
                ax_sub = fig2.add_subplot(n_cards, 1, idx_card + 1)
                arr_img = np.asarray(img_data)
                if is_mask or arr_img.ndim == 2:
                    ax_sub.imshow(arr_img, cmap="gray", vmin=0, vmax=255)
                else:
                    ax_sub.imshow(arr_img.astype(np.uint8))
                ax_sub.set_title(label, fontsize=10.5, pad=6)
                ax_sub.axis("off")
            pdf.savefig(fig2, bbox_inches="tight")
            plt.close(fig2)

    buf.seek(0)
    return buf.getvalue()


def preprocess_for_preview(image):
    """Return original, resized (224x224), CLAHE preview, and normalized array."""
    original, resized, normalized, original_size = prepare_image(image)
    rgb_array = np.asarray(resized)
    lab = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.cvtColor(
        cv2.merge((clahe.apply(l_channel), a_channel, b_channel)),
        cv2.COLOR_LAB2RGB,
    )
    return original, resized, enhanced, normalized, original_size


@st.cache_resource(show_spinner="Loading the trained EfficientNetB0 model...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH.relative_to(ROOT)}"
        )
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def show_file_gallery(folder, title, limit=12):
    st.subheader(title)
    images = list_files(folder, IMAGE_EXTENSIONS)
    if not images:
        st.info("No image outputs have been saved in this folder yet.")
        return
    st.caption(f"{len(images)} image(s) found.")
    cols = st.columns(3)
    for i, path in enumerate(images[:limit]):
        with cols[i % 3]:
            st.image(str(path), caption=path.name, use_container_width=True)


def show_csv_viewer(folder, key_prefix):
    files = list_files(folder, {".csv"})
    if not files:
        st.info("No CSV reports found.")
        return
    selected = st.selectbox(
        "Select CSV report",
        files,
        format_func=lambda p: str(p.relative_to(ROOT)),
        key=f"{key_prefix}_csv",
    )
    try:
        df = read_csv(str(selected))
        st.caption(f"{len(df):,} rows · {len(df.columns)} columns")
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download CSV",
            selected.read_bytes(),
            file_name=selected.name,
            mime="text/csv",
            key=f"{key_prefix}_download",
        )
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")


def get_metric_value(data, candidates):
    if not isinstance(data, dict):
        return None
    lowered = {str(k).lower(): v for k, v in data.items()}
    for candidate in candidates:
        if candidate.lower() in lowered:
            try:
                return float(lowered[candidate.lower()])
            except (TypeError, ValueError):
                pass
    return None


def clear_uploaded_image():
    for key in (
        "retina_image_bytes",
        "retina_image_name",
        "shared_retinal_upload",
        "prediction_results",
        "prediction_image",
        "gradcam_heatmap",
        "gradcam_overlay",
        "vessel_mask",
        "processed_image",
        "clahe_image",
        "normalized_image",
    ):
        st.session_state.pop(key, None)


# ------------------------- Sidebar -------------------------
st.sidebar.markdown("## 👁️ RetinaCare AI")
st.sidebar.caption("Diabetic Retinopathy Research Prototype")
page = st.sidebar.radio(
    "Navigate",
    [
        "Home",
        "Image Processing",
        "Model Prediction",
        "Evaluation Results",
        "Blood Vessel Segmentation",
        "Grad-CAM",
        "Patient Report",
        "Hologram View",
    ],
)
st.sidebar.divider()
st.sidebar.caption("APTOS 2019 · Five-class classification")
st.sidebar.caption("Educational/research use only")


# ---------------------------------------------------------
# Shared Image Upload
# ---------------------------------------------------------
st.sidebar.divider()
st.sidebar.subheader("Patient Image")

uploaded_file = st.sidebar.file_uploader(
    "Upload retinal image",
    type=["png", "jpg", "jpeg", "tif", "tiff"],
    key="shared_retinal_upload",
)

if uploaded_file is not None:
    new_bytes = uploaded_file.getvalue()
    if st.session_state.get("retina_image_bytes") != new_bytes:
        st.session_state.pop("prediction_results", None)
        st.session_state.pop("prediction_image", None)
        st.session_state.pop("gradcam_heatmap", None)
        st.session_state.pop("gradcam_overlay", None)
        st.session_state.pop("vessel_mask", None)
    st.session_state["retina_image_bytes"] = new_bytes
    st.session_state["retina_image_name"] = uploaded_file.name

active_image = None

if st.session_state.get("retina_image_bytes"):
    active_image = Image.open(
        BytesIO(st.session_state["retina_image_bytes"])
    ).copy()

    st.sidebar.success("Image loaded successfully")
    st.sidebar.caption(
        st.session_state.get("retina_image_name", "Uploaded image")
    )

    if st.sidebar.button("Clear uploaded image"):
        clear_uploaded_image()
        st.rerun()
else:
    st.sidebar.info("Upload an image to activate the analysis pages.")



def build_hologram_quad(
    pil_img: Image.Image,
    canvas_size: int = 900,
    tile_size: int = 230,
) -> Image.Image:
    base = pil_img.convert("RGB").resize(
        (tile_size, tile_size),
        Image.Resampling.LANCZOS,
    )

    # Smooth circular mask so the retinal image looks clean on a black background
    mask = Image.new("L", (tile_size, tile_size), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((4, 4, tile_size - 4, tile_size - 4), fill=255)

    canvas = Image.new("RGB", (canvas_size, canvas_size), (0, 0, 0))
    cx = (canvas_size - tile_size) // 2
    margin = 24

    # Top (0 deg - outward up)
    top_img = base.rotate(0)
    canvas.paste(top_img, (cx, margin), mask)

    # Bottom (180 deg - outward down)
    bot_img = base.rotate(180)
    canvas.paste(bot_img, (cx, canvas_size - tile_size - margin), mask)

    # Left (90 deg - outward left)
    left_img = base.rotate(90)
    canvas.paste(left_img, (margin, cx), mask)

    # Right (270 deg - outward right)
    right_img = base.rotate(270)
    canvas.paste(right_img, (canvas_size - tile_size - margin, cx), mask)

    return canvas


# ------------------------- Home -------------------------
if page == "Home":
    st.markdown("""
    <div class="hero">
      <h1>RetinaCare AI</h1>
      <p>Retinal image processing, diabetic retinopathy model research,
      vessel analysis, explainability, and evaluation dashboard.</p>
    </div>
    """, unsafe_allow_html=True)

    st.write(
        "An integrated research prototype for retinal image preprocessing, "
        "five-class model inference, blood-vessel visualization, Grad-CAM, "
        "and reviewing the team's recorded test results."
    )
    a, b, c, d = st.columns([1.35, 0.85, 1.45, 1.25])
    a.metric("Dataset", "APTOS 2019")
    b.metric("Classes", "5")
    c.metric("Backbone", "EfficientNetB0")
    d.metric("Input size", "224 × 224")

    st.subheader("Project workflow")
    cols = st.columns(4)
    modules = [
        ("Image Processing", "Resize, normalization, and CLAHE preview."),
        ("Model Prediction", "Run the saved EfficientNetB0 checkpoint."),
        ("Vessel Segmentation", "Classical green-channel vessel extraction."),
        ("Grad-CAM", "Visualize image regions influencing model output."),
    ]
    for col, (heading, desc) in zip(cols, modules):
        with col:
            st.markdown(f"#### {heading}")
            st.write(desc)

    st.info(
        "Research prototype only. It is not a medical device and must not "
        "be used to diagnose, screen, or make treatment decisions."
    )


# ------------------------- Hologram View -------------------------
elif page == "Hologram View":
    st.title("Hologram View")
    st.write(
        "4-sided Pepper's Ghost pyramid projection calibrated for a 25 cm x 16 cm tablet."
    )

    if active_image is not None:
        original, resized, arr, _ = prepare_image(active_image.copy())

        option_labels = [
            "Original Retinal",
            "Resized Retinal (224x224)",
            "CLAHE Enhanced",
            "Grad-CAM Overlay",
        ]
        if "vessel_overlay" in st.session_state:
            option_labels.append("Vessel Segmentation Overlay")

        selected_label = st.selectbox("Select source from pipeline", option_labels)

        source_images = {}
        for lbl in option_labels:
            if lbl == "Original Retinal":
                pil_src = original
            elif lbl == "Resized Retinal (224x224)":
                pil_src = resized
            elif lbl == "CLAHE Enhanced":
                pil_src = (
                    apply_clahe(resized) if "apply_clahe" in globals() else resized
                )
            elif lbl == "Grad-CAM Overlay":
                if "gradcam_overlay" in st.session_state:
                    pil_src = Image.fromarray(st.session_state["gradcam_overlay"])
                else:
                    with st.spinner("Generating Grad-CAM for hologram projection..."):
                        model = load_model()
                        _, _, overlay = generate_gradcam(model, arr, resized)
                        st.session_state["gradcam_overlay"] = overlay
                        pil_src = Image.fromarray(overlay)
            else:
                pil_src = Image.fromarray(st.session_state["vessel_overlay"])

            buf_item = io.BytesIO()
            build_hologram_quad(pil_src).save(buf_item, format="PNG")
            source_images[lbl] = base64.b64encode(buf_item.getvalue()).decode("utf-8")

        start_idx = option_labels.index(selected_label)
        slides_json = json.dumps(
            [
                {
                    "label": lbl,
                    "src": f"data:image/png;base64,{source_images[lbl]}",
                }
                for lbl in option_labels
            ]
        )
        raw_png = base64.b64decode(source_images[selected_label])

        components.html(
            f"""
            <style>
              .holo-box {{
                background: #000000;
                padding: 12px;
                border-radius: 10px;
                text-align: center;
              }}
              .holo-stage {{
                position: relative;
                width: 100%;
                aspect-ratio: 25 / 16;
                max-height: 76vh;
                margin: 0 auto;
                background: #000000;
                display: flex;
                align-items: center;
                justify-content: center;
                overflow: hidden;
              }}
              .holo-stage img {{
                width: 100%;
                height: 100%;
                object-fit: contain;
                background: #000000;
              }}
              .nav-arrow {{
                position: absolute;
                top: 50%;
                transform: translateY(-50%);
                width: 42px;
                height: 42px;
                border-radius: 50%;
                border: 1px solid rgba(255, 255, 255, 0.25);
                background: rgba(20, 20, 20, 0.75);
                color: #ffffff;
                font-size: 22px;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                z-index: 5;
              }}
              .nav-prev {{ left: 16px; }}
              .nav-next {{ right: 16px; }}
              .holo-fs-btn {{
                margin-top: 10px;
                padding: 8px 18px;
                background: #0f766e;
                color: #ffffff;
                border: none;
                border-radius: 6px;
                font-size: 14px;
                cursor: pointer;
              }}
              .holo-stage:fullscreen,
              .holo-stage:-webkit-full-screen {{
                width: 100vw;
                height: 100vh;
                max-height: 100vh;
                aspect-ratio: auto;
                background: #000000;
              }}
            </style>
            <div class="holo-box">
              <div id="holoStage" class="holo-stage">
                <button class="nav-arrow nav-prev" type="button" onclick="stepSlide(-1)">&#8249;</button>
                <img id="holoImg" src="" alt="Hologram Projection" />
                <button class="nav-arrow nav-next" type="button" onclick="stepSlide(1)">&#8250;</button>
              </div>
              <button class="holo-fs-btn" type="button" onclick="goFullscreen()">
                Full Screen (25 x 16 cm)
              </button>
              <div id="holoCaption" style="color:#e2e8f0;font-size:12px;margin-top:6px;"></div>
            </div>
            <script>
              const slides = {slides_json};
              let idx = {start_idx};
              function renderSlide() {{
                document.getElementById("holoImg").src = slides[idx].src;
                document.getElementById("holoCaption").textContent = slides[idx].label;
              }}
              function stepSlide(delta) {{
                idx = (idx + delta + slides.length) % slides.length;
                renderSlide();
              }}
              function goFullscreen() {{
                const el = document.getElementById("holoStage");
                if (el.requestFullscreen) {{
                  el.requestFullscreen();
                }} else if (el.webkitRequestFullscreen) {{
                  el.webkitRequestFullscreen();
                }}
              }}
              renderSlide();
            </script>
            """,
            height=560,
        )

        st.download_button(
            label="Download Hologram PNG",
            data=raw_png,
            file_name="retinacare_hologram.png",
            mime="image/png",
        )
    else:
        st.info("Upload a retinal image from the sidebar first.")

        
# ------------------------- Image Processing -------------------------
elif page == "Image Processing":

    st.title("Image Processing")

    st.write(
        "Inspect the original, resized, normalized, "
        "and CLAHE-enhanced retinal image."
    )

    if active_image is not None:

        try:
            original, resized, arr, original_size = prepare_image(
                active_image
            )

            # CLAHE preprocessing in LAB color space
            rgb_array = np.asarray(resized)

            lab = cv2.cvtColor(
                rgb_array,
                cv2.COLOR_RGB2LAB
            )

            l, a, b = cv2.split(lab)

            clahe = cv2.createCLAHE(
                clipLimit=2.0,
                tileGridSize=(8, 8)
            )

            enhanced_l = clahe.apply(l)

            enhanced = cv2.cvtColor(
                cv2.merge((enhanced_l, a, b)),
                cv2.COLOR_LAB2RGB
            )

            # Display images
            c1, c2, c3 = st.columns(3)

            c1.image(
                original,
                caption="Original Image",
                use_container_width=True
            )

            c2.image(
                resized,
                caption="Resized (224 × 224)",
                use_container_width=True
            )

            c3.image(
                enhanced,
                caption="CLAHE Enhanced",
                use_container_width=True
            )

            # Save processed images in session
            st.session_state["processed_image"] = np.asarray(resized)
            st.session_state["clahe_image"] = enhanced
            st.session_state["normalized_image"] = arr

            # Image information
            st.subheader("Image Information")

            x, y, z = st.columns(3)

            x.metric(
                "Original Dimensions",
                f"{original_size[0]} × {original_size[1]}"
            )

            y.metric(
                "Model Input",
                "224 × 224 × 3"
            )

            z.metric(
                "Normalized Range",
                f"{arr.min():.2f} – {arr.max():.2f}"
            )

            st.caption(
                "CLAHE is displayed as a separate enhancement preview. "
                "The selected E4 model uses the resized RGB pipeline."
            )

        except Exception as exc:
            st.error(f"Image processing failed: {exc}")

    else:
        st.info(
            "Upload a retinal image from the sidebar first."
        )

    st.divider()

    # Saved preprocessing reports
    st.subheader("Saved Preprocessing Reports")

    reports = list_files(RESULTS, {".json"})

    if reports:

        selected = st.selectbox(
            "Choose JSON report",
            reports,
            format_func=lambda p: str(p.relative_to(ROOT)),
            key="preprocessing_json"
        )

        try:
            st.json(read_json(str(selected)))

        except Exception as exc:
            st.error(f"Could not read report: {exc}")

    else:
        st.info("No preprocessing JSON reports found.")

    show_file_gallery(
        RESULTS / "experiments",
        "Preprocessing Experiment Images",
        9
    )


# ------------------------- Model Prediction -------------------------
elif page == "Model Prediction":
    st.title("Model Prediction")
    st.write(
        "Run the trained EfficientNetB0 checkpoint using the image "
        "uploaded once from the sidebar."
    )
    st.caption("Checkpoint: Model/experiments/e4_resized_ft50.keras")

    if active_image is not None:
        image = active_image.copy()
        original, resized, arr, original_size = prepare_image(image)
        try:
            c1, c2 = st.columns(2)
            with c1:
                st.image(
                    original,
                    caption="Uploaded retinal image",
                    use_container_width=True,
                )
            with c2:
                st.image(
                    resized,
                    caption="Model input (224 × 224)",
                    use_container_width=True,
                )

            run_pred = st.button("Run EfficientNetB0 prediction", type="primary")
            if run_pred:
                with st.spinner("Running model prediction and generating Grad-CAM..."):
                    model = load_model()
                    probs, heatmap_uint8, overlay = generate_gradcam(
                        model, arr, resized
                    )

                    if probs.shape[0] != len(CLASS_NAMES):
                        raise ValueError(
                            f"Expected 5 class scores, received {probs.shape[0]}."
                        )

                    idx = int(np.argmax(probs))

                    st.session_state["prediction_results"] = {
                        "predicted_class": CLASS_NAMES[idx],
                        "confidence": float(probs[idx]),
                        "probabilities": {
                            CLASS_NAMES[i]: float(probs[i])
                            for i in range(len(CLASS_NAMES))
                        },
                    }
                    st.session_state["gradcam_heatmap"] = heatmap_uint8
                    st.session_state["gradcam_overlay"] = overlay
                    st.session_state["prediction_image"] = np.asarray(resized)

                st.success(
                    f"Predicted class: {CLASS_NAMES[idx]} "
                    f"({probs[idx] * 100:.2f}%)"
                )

                st.subheader("Class Probabilities")
                probability_df = pd.DataFrame({
                    "DR Grade": CLASS_NAMES,
                    "Probability (%)": [
                        float(p * 100)
                        for p in probs
                    ],
                })
                st.dataframe(
                    probability_df.sort_values(
                        "Probability (%)",
                        ascending=False,
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

                fig_prob, ax_prob = plt.subplots(figsize=(7, 3))
                sorted_df = probability_df.sort_values(
                    "Probability (%)",
                    ascending=True,
                )
                ax_prob.barh(
                    sorted_df["DR Grade"],
                    sorted_df["Probability (%)"],
                    color="#0f766e",
                )
                ax_prob.set_xlabel("Probability (%)")
                ax_prob.set_xlim(
                    0,
                    max(100, sorted_df["Probability (%)"].max() * 1.15),
                )
                ax_prob.grid(axis="x", linestyle="--", alpha=0.35)
                st.pyplot(fig_prob, use_container_width=True)
                plt.close(fig_prob)

                st.caption(
                    "Probabilities represent the model's outputs, "
                    "not the confirmed probability that a patient has a disease."
                )

                st.divider()
                st.subheader("Grad-CAM Visualization")
                g1, g2, g3 = st.columns(3, gap="large")
                with g1:
                    st.image(
                        resized,
                        caption="Original Model Input",
                        use_container_width=True,
                    )
                with g2:
                    st.image(
                        heatmap_uint8,
                        caption="Grad-CAM Heatmap",
                        clamp=True,
                        use_container_width=True,
                    )
                with g3:
                    st.image(
                        overlay,
                        caption="Grad-CAM Overlay",
                        use_container_width=True,
                    )

                st.caption(
                    "Grad-CAM visualizes regions influencing this model's output "
                    "and does not serve as a medical or diagnostic proof."
                )

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
    else:
        st.info("Upload a retinal image from the sidebar first.")


# ------------------------- Evaluation Results -------------------------
elif page == "Evaluation Results":
    st.title("Evaluation Results")
    st.write("Recorded evaluation results from the held-out APTOS 2019 test set.")

    metrics_path = MODEL_DIR / "experiments" / "final_test_evaluation" / "test_metrics.json"
    if not metrics_path.exists():
        metrics_path = MODEL_DIR / "experiments" / "test_evaluated.json"
    if not metrics_path.exists():
        metrics_path = EVALUATION / "test_metrics.json"

    if metrics_path.exists():
        try:
            metrics = read_json(str(metrics_path))
            st.caption(f"Source: {metrics_path.relative_to(ROOT)}")
            acc = get_metric_value(metrics, ["accuracy", "test_accuracy"])
            f1 = get_metric_value(metrics, ["macro_f1", "f1_macro", "macro-f1"])
            qwk = get_metric_value(metrics, ["qwk", "quadratic_weighted_kappa"])
            count = get_metric_value(metrics, ["samples", "test_samples", "n_samples"])

            cols = st.columns(4)
            if acc is not None:
                cols[0].metric("Test Accuracy", f"{acc * 100:.2f}%")
            if f1 is not None:
                cols[1].metric("Macro-F1", f"{f1:.4f}")
            if qwk is not None:
                cols[2].metric("QWK", f"{qwk:.4f}")
            if count is not None:
                cols[3].metric("Test samples", f"{int(count)}")
            with st.expander("View complete metrics JSON"):
                st.json(metrics)
        except Exception as exc:
            st.error(f"Could not read metrics JSON: {exc}")
    else:
        st.warning("No test_metrics.json file found. Browse the CSV reports below.")

    st.divider()
    st.subheader("Confusion matrix")
    matrix_candidates = [
        EVALUATION / "test_confusion_matrix.png",
        MODEL_DIR / "experiments" / "final_test_evaluation" / "test_confusion_matrix.png",
    ]
    matrix_image = next((p for p in matrix_candidates if p.exists()), None)
    if matrix_image:
        st.image(str(matrix_image), caption="Saved test confusion matrix", use_container_width=True)
    else:
        matrix_csv = [
            EVALUATION / "test_confusion_matrix.csv",
            MODEL_DIR / "experiments" / "final_test_evaluation" / "test_confusion_matrix.csv",
        ]
        matrix_csv = next((p for p in matrix_csv if p.exists()), None)
        if matrix_csv:
            df = read_csv(str(matrix_csv))
            st.dataframe(df, use_container_width=True)
            try:
                st.bar_chart(df.set_index(df.columns[0]))
            except Exception:
                pass
        else:
            st.info("No saved confusion matrix image or CSV was found.")

    st.divider()
    st.subheader("Evaluation CSV Reports")
    st.markdown("""**Class Encoding Reference**
| Class ID | DR Grade |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |""")
    st.info("""CSV column explanation:
- diagnosis: Ground-truth class label.
- pred: Model-predicted class.
- prob_0: Probability of No DR.
- prob_1: Probability of Mild.
- prob_2: Probability of Moderate.
- prob_3: Probability of Severe.
- prob_4: Probability of Proliferative DR.""")
    show_csv_viewer(EVALUATION, "evaluation")


# ------------------------- Blood Vessel Segmentation -------------------------
elif page == "Blood Vessel Segmentation":
    st.title("Blood Vessel Segmentation")
    st.write(
        "Classical green-channel processing to create a vessel-like mask "
        "from the shared retinal image."
    )

    if active_image is not None:
        image = ImageOps.exif_transpose(
            active_image.copy()
        ).convert("RGB")
        try:
            rgb = np.asarray(image)
            green = rgb[:, :, 1]

            clahe = cv2.createCLAHE(
                clipLimit=2.0,
                tileGridSize=(8, 8),
            )
            enhanced = clahe.apply(green)

            responses = []
            for size in (9, 15):
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (size, size),
                )
                response = cv2.morphologyEx(
                    enhanced,
                    cv2.MORPH_BLACKHAT,
                    kernel,
                )
                responses.append(response)

            vessel_response = cv2.max(responses[0], responses[1])
            vessel_response = cv2.GaussianBlur(
                vessel_response,
                (3, 3),
                0,
            )

            _, mask = cv2.threshold(
                vessel_response,
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )

            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                mask,
                8,
            )

            cleaned = np.zeros_like(mask)
            for component in range(1, count):
                if stats[component, cv2.CC_STAT_AREA] >= 8:
                    cleaned[labels == component] = 255

            cleaned = cv2.morphologyEx(
                cleaned, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            )
            st.session_state["vessel_mask"] = cleaned

            overlay = rgb.copy()
            selected_pixels = cleaned > 0
            overlay[selected_pixels] = (
                0.45 * overlay[selected_pixels]
                + 0.55 * np.array([255, 40, 40])
            ).astype(np.uint8)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(
                    rgb,
                    caption="Original fundus image",
                    use_container_width=True,
                )
            with c2:
                st.image(
                    cleaned,
                    caption="Extracted vessel-like mask",
                    clamp=True,
                    use_container_width=True,
                )
            with c3:
                st.image(
                    overlay,
                    caption="Overlay",
                    use_container_width=True,
                )

            vessel_percentage = (
                np.count_nonzero(cleaned) / cleaned.size
            ) * 100

            st.metric(
                "Mask coverage",
                f"{vessel_percentage:.2f}%",
            )

            st.caption(
                "This is a classical image-processing visualization, "
                "not a trained vessel-segmentation model. The mask may "
                "include non-vessel structures and has not been validated "
                "against vessel ground-truth annotations."
            )

            st.download_button(
                "Download binary vessel mask",
                data=cv2.imencode(".png", cleaned)[1].tobytes(),
                file_name="retinal_vessel_mask.png",
                mime="image/png",
            )

        except Exception as exc:
            st.error(f"Vessel extraction failed: {exc}")
    else:
        st.info("Upload a retinal image from the sidebar first.")


# ------------------------- Grad-CAM -------------------------
elif page == "Grad-CAM":
    st.title("Grad-CAM")
    st.write(
        "Visualize image regions that influence the selected "
        "EfficientNetB0 prediction."
    )

    if active_image is not None:
        image = active_image.copy()
        original, resized, arr, original_size = prepare_image(image)
        try:
            c1, c2 = st.columns(2)
            with c1:
                st.image(
                    original,
                    caption="Original image",
                    use_container_width=True,
                )
            with c2:
                st.image(
                    resized,
                    caption="Model input (224 × 224)",
                    use_container_width=True,
                )

            gen_cam = st.button("Generate Grad-CAM", type="primary")
            if gen_cam:
                with st.spinner("Generating prediction and Grad-CAM..."):
                    model = load_model()
                    probs, heatmap_uint8, overlay = generate_gradcam(
                        model, arr, resized
                    )
                    idx = int(np.argmax(probs))
                    st.session_state["gradcam_heatmap"] = heatmap_uint8
                    st.session_state["gradcam_overlay"] = overlay
                    st.session_state["prediction_image"] = np.asarray(resized)
                    st.session_state["prediction_results"] = {
                        "predicted_class": CLASS_NAMES[idx],
                        "confidence": float(probs[idx]),
                        "probabilities": {
                            CLASS_NAMES[i]: float(probs[i])
                            for i in range(len(CLASS_NAMES))
                        },
                    }

                st.success(
                    f"Model prediction: {CLASS_NAMES[idx]} "
                    f"({probs[idx] * 100:.2f}%)"
                )

                st.divider()
                st.subheader("Grad-CAM Visualization")
                c1, c2, c3 = st.columns(3, gap="large")
                with c1:
                    st.image(
                        resized,
                        caption="Original Model Input",
                        use_container_width=True,
                    )
                with c2:
                    st.image(
                        heatmap_uint8,
                        caption="Grad-CAM Heatmap",
                        clamp=True,
                        use_container_width=True,
                    )
                with c3:
                    st.image(
                        overlay,
                        caption="Grad-CAM Overlay",
                        use_container_width=True,
                    )

                st.caption(
                    "Grad-CAM is an explanatory visualization of model "
                    "behavior. It does not establish clinical correctness "
                    "and is not a diagnostic result."
                )

        except Exception as exc:
            st.error(f"Grad-CAM could not be generated: {exc}")
    else:
        st.info("Upload a retinal image from the sidebar first.")


# ------------------------- Patient Report -------------------------
elif page == "Patient Report":
    st.title("RetinaCare AI - Patient Report")

    st.write(
        "Consolidated retinal image analysis and model research report "
        "for the current patient image."
    )

    if active_image is None:
        st.warning("Please upload a retinal image from the sidebar.")

    elif "prediction_results" not in st.session_state:
        st.info("Run Model Prediction first to generate the report.")

    else:
        results = st.session_state["prediction_results"]
        predicted_class = results["predicted_class"]
        confidence = results["confidence"]
        probabilities = results["probabilities"]
        image_name = st.session_state.get("retina_image_name", "Uploaded image")

        st.subheader("1. Uploaded Retinal Image")
        st.image(
            active_image,
            caption=f"Uploaded Retinal Fundus Image ({image_name})",
            width=400,
        )

        st.subheader("2. Model Prediction")
        c1, c2 = st.columns(2)
        c1.metric("Predicted DR Grade", predicted_class)
        c2.metric("Model Confidence", f"{confidence * 100:.2f}%")

        st.subheader("3. Class Probabilities")
        prob_table = pd.DataFrame({
            "DR Grade": CLASS_NAMES,
            "Probability (%)": [
                float(probabilities.get(name, 0.0) * 100)
                for name in CLASS_NAMES
            ],
        }).sort_values("Probability (%)", ascending=False)
        st.dataframe(prob_table, use_container_width=True, hide_index=True)

        st.subheader("4. Available Image Outputs")
        output_cards = []
        if "clahe_image" in st.session_state:
            output_cards.append(("CLAHE Preview", st.session_state["clahe_image"], False))
        if "gradcam_overlay" in st.session_state:
            output_cards.append(("Grad-CAM Overlay", st.session_state["gradcam_overlay"], False))
        if "vessel_mask" in st.session_state:
            output_cards.append(("Vessel Mask", st.session_state["vessel_mask"], True))

        if output_cards:
            cols = st.columns(len(output_cards), gap="large")
            for col, (label, img_data, is_mask) in zip(cols, output_cards):
                with col:
                    st.image(
                        img_data,
                        caption=label,
                        clamp=is_mask,
                        use_container_width=True,
                    )
        else:
            st.caption(
                "No optional enhancement, Grad-CAM, or vessel mask outputs "
                "generated yet for this session."
            )

        st.divider()
        st.warning(
            "Research and educational use only. "
            "This system is not a medical device. "
            "Its predictions must not be used for diagnosis "
            "or treatment decisions."
        )

        try:
            pdf_bytes = build_patient_report_pdf(
                image_name=image_name,
                predicted_class=predicted_class,
                confidence=confidence,
                probabilities=probabilities,
                uploaded_pil_image=active_image,
                output_cards=output_cards,
            )
            st.download_button(
                "Download Patient Report (PDF)",
                data=pdf_bytes,
                file_name="RetinaCare_Patient_Report.pdf",
                mime="application/pdf",
                type="primary",
            )
        except Exception as exc:
            st.error(f"Could not generate PDF report: {exc}")
            report_text = (
                "RETINACARE AI - PATIENT REPORT\n"
                "================================\n\n"
                f"Image File: {image_name}\n"
                f"Predicted DR Grade: {predicted_class}\n"
                f"Model Confidence: {confidence * 100:.2f}%\n\n"
                "CLASS PROBABILITIES\n"
                "------------------\n"
            )
            for name in CLASS_NAMES:
                report_text += (
                    f"{name}: {probabilities.get(name, 0.0) * 100:.2f}%\n"
                )
            report_text += (
                "\nIMPORTANT:\n"
                "Research and educational output only.\n"
                "Not a confirmed medical diagnosis.\n"
            )
            st.download_button(
                "Download Patient Report (TXT fallback)",
                data=report_text,
                file_name="RetinaCare_Patient_Report.txt",
                mime="text/plain",
            )


st.sidebar.divider()
st.sidebar.caption("RetinaCare AI · APTOS 2019")
st.sidebar.caption("Educational / research prototype")