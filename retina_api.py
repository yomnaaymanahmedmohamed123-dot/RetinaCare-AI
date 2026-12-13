import base64
import io
import uuid
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "retinacare" / "e4_resized_ft50.keras"
RESULTS_DIR = BASE_DIR / "retina_api_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

MAX_FILE_SIZE = 15 * 1024 * 1024

app = FastAPI(
    title="RetinaCare AI API",
    description="Retinal image classification and Grad-CAM service",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.mount(
    "/results",
    StaticFiles(directory=str(RESULTS_DIR)),
    name="results"
)

print("Loading RetinaCare model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
backbone = model.get_layer("efficientnetb0")

feature_extractor = tf.keras.Model(
    inputs=backbone.input,
    outputs=backbone.get_layer("top_activation").output
)

gap_layer = model.get_layer("global_average_pooling2d")
dropout_layer = model.get_layer("dropout")
classifier_layer = model.get_layer("classification_head")

print("RetinaCare model loaded successfully.")


def prepare_image(image):
    image = ImageOps.exif_transpose(image).convert("RGB")

    image = ImageOps.pad(
        image,
        (224, 224),
        method=Image.Resampling.LANCZOS,
        color=(0, 0, 0),
        centering=(0.5, 0.5)
    )

    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0), image


def generate_gradcam(input_tensor, image, class_index):
    with tf.GradientTape() as tape:
        features = feature_extractor(input_tensor, training=False)
        tape.watch(features)

        pooled = gap_layer(features)
        dropped = dropout_layer(pooled, training=False)
        predictions = classifier_layer(dropped)

        score = predictions[:, class_index]

    gradients = tape.gradient(score, features)

    if gradients is None:
        raise RuntimeError("Could not calculate Grad-CAM gradients.")

    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))

    heatmap = tf.reduce_sum(
        features[0] * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        (224, 224)
    ).numpy().squeeze()

    original = np.asarray(image).astype(np.float32) / 255.0

    colored = tf.keras.utils.array_to_img(
        np.stack([heatmap, heatmap, heatmap], axis=-1)
    )

    colored = np.asarray(colored).astype(np.float32) / 255.0

    import matplotlib.pyplot as plt

    colored = plt.cm.jet(heatmap)[..., :3]
    overlay = np.clip(
        0.65 * original + 0.35 * colored,
        0,
        1
    )

    output = Image.fromarray(
        (overlay * 255).astype(np.uint8)
    )

    filename = f"gradcam_{uuid.uuid4().hex}.jpg"
    output_path = RESULTS_DIR / filename
    output.save(output_path, quality=95)

    return filename


@app.get("/")
def root():
    return {
        "service": "RetinaCare AI",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "APTOS_EfficientNetB0",
        "classes": CLASS_NAMES
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 15 MB."
        )

    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
        input_tensor, processed_image = prepare_image(image)
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded image."
        )

    predictions = model.predict(input_tensor, verbose=0)[0]

    class_index = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[class_index]
    confidence = float(predictions[class_index])

    try:
        gradcam_filename = generate_gradcam(
            input_tensor,
            processed_image,
            class_index
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Grad-CAM generation failed: {str(error)}"
        )

    return {
        "success": True,
        "predicted_class": predicted_class,
        "class_index": class_index,
        "confidence": confidence,
        "probabilities": {
            name: float(predictions[index])
            for index, name in enumerate(CLASS_NAMES)
        },
        "gradcam_url": f"/results/{gradcam_filename}",
        "model": "APTOS_EfficientNetB0",
        "notice": "For educational and research use only. Not a medical diagnosis."
    }
