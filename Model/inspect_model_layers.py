from pathlib import Path
import tensorflow as tf

# Project paths
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "Model"

MODEL_PATH = (
    MODEL_DIR
    / "experiments"
    / "e4_resized_ft50.keras"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH.relative_to(ROOT)}. "
        "Extract the model ZIP file into the Model folder first."
    )

print("=" * 60)
print("LOADING MODEL")
print("=" * 60)
print("Model:", MODEL_PATH)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("\nMODEL SUMMARY")
model.summary()


def inspect_conv_layers(model, prefix=""):
    for layer in model.layers:

        if isinstance(layer, tf.keras.layers.Conv2D):
            print(
                prefix,
                layer.name,
                layer.output.shape
            )

        elif isinstance(layer, tf.keras.Model):
            print("\nNested model:", layer.name)

            inspect_conv_layers(
                layer,
                prefix=prefix + layer.name + "/"
            )


print("\n" + "=" * 60)
print("CONVOLUTIONAL LAYERS")
print("=" * 60)

inspect_conv_layers(model)

print("\nInspection completed.")