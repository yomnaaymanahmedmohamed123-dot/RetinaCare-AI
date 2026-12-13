import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "retinacare" / "e4_resized_ft50.keras"
IMAGE_PATH = BASE / "WhatsApp Image 2026-12-13 at 10.57.11 PM.jpeg"
OUTPUT_PATH = BASE / "retina_test_data" / "gradcam_result.jpg"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
backbone = model.get_layer("efficientnetb0")

grad_model = tf.keras.Model(
    inputs=backbone.input,
    outputs=[backbone.get_layer("top_activation").output, backbone.output]
)

image = Image.open(IMAGE_PATH).convert("RGB")
resized = ImageOps.pad(
    image,
    (224, 224),
    method=Image.Resampling.LANCZOS,
    color=(0, 0, 0),
    centering=(0.5, 0.5)
)

x = np.expand_dims(np.asarray(resized, dtype=np.float32) / 255.0, axis=0)

with tf.GradientTape() as tape:
    features, _ = grad_model(x, training=False)
    tape.watch(features)

    output = model.layers[2](features)
    output = model.layers[3](output, training=False)
    predictions = model.layers[4](output)

    class_index = tf.argmax(predictions[0])
    class_score = predictions[:, class_index]

grads = tape.gradient(class_score, features)
weights = tf.reduce_mean(grads, axis=(0, 1, 2))
heatmap = tf.reduce_sum(features[0] * weights, axis=-1)
heatmap = tf.maximum(heatmap, 0)
heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
heatmap = tf.image.resize(heatmap[..., tf.newaxis], (224, 224)).numpy().squeeze()

original = np.asarray(resized).astype(np.float32) / 255.0
colored = plt.cm.jet(heatmap)[..., :3]
overlay = np.clip(0.65 * original + 0.35 * colored, 0, 1)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(original)
plt.title("Input Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(overlay)
plt.title("Grad-CAM")
plt.axis("off")

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")
plt.close()

print("Grad-CAM generated successfully")
print("Saved to:", OUTPUT_PATH)
print("Predicted class index:", int(class_index))
