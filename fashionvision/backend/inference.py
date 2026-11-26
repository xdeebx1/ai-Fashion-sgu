"""Model loading and shared Fashion-MNIST image preprocessing."""

import base64
import io
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

MODEL_PATH = Path(__file__).resolve().parent.parent / "outputs" / "best_model.keras"


def load_model():
    """Load the saved model once and surface a clear startup error if absent."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing trained model: {MODEL_PATH}. "
            "Run training first and keep best_model.keras in outputs/."
        )
    return tf.keras.models.load_model(MODEL_PATH)


MODEL = load_model()


def resolve_invert_mode(pil_image: Image.Image, invert):
    """Resolve auto/manual inversion using the outermost two-pixel grayscale frame."""
    mode = str(invert).strip().lower()
    if mode in ("true", "false"):
        return mode == "true"
    if mode != "auto":
        raise ValueError("Invert mode must be 'auto', 'true', or 'false'.")

    # Composite transparent pixels before border analysis and grayscale conversion.
    if pil_image.mode in ("RGBA", "LA") or "transparency" in pil_image.info:
        rgba = pil_image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        pil_image = Image.alpha_composite(background, rgba).convert("RGB")

    grayscale = pil_image.convert("L")
    pixels = np.asarray(grayscale, dtype=np.uint8)
    height, width = pixels.shape
    frame_width = min(2, width)
    frame_height = min(2, height)
    outermost_frame = np.concatenate(
        (
            pixels[:frame_height, :].ravel(),
            pixels[-frame_height:, :].ravel(),
            pixels[:, :frame_width].ravel(),
            pixels[:, -frame_width:].ravel(),
        )
    )
    # A light border means the source is likely a photo, so match dark training.
    return float(np.median(outermost_frame)) > 127


def preprocess_image(pil_image: Image.Image, invert="auto"):
    """Convert an uploaded PIL image to the exact 28x28 training format."""
    # Composite transparent PNG pixels onto white before grayscale conversion.
    if pil_image.mode in ("RGBA", "LA") or "transparency" in pil_image.info:
        rgba = pil_image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        pil_image = Image.alpha_composite(background, rgba).convert("RGB")

    grayscale = pil_image.convert("L")

    # Average the four corners to estimate the plain-background color.
    width, height = grayscale.size
    corners = [
        grayscale.getpixel((0, 0)),
        grayscale.getpixel((width - 1, 0)),
        grayscale.getpixel((0, height - 1)),
        grayscale.getpixel((width - 1, height - 1)),
    ]
    corner_color = int(round(sum(corners) / len(corners)))

    # Preserve aspect ratio, center it in a square, and use the corner color.
    square_size = max(width, height)
    square = Image.new("L", (square_size, square_size), corner_color)
    pasted = grayscale.copy()
    pasted.thumbnail((square_size, square_size), Image.Resampling.LANCZOS)
    square.paste(pasted, ((square_size - pasted.width) // 2,
                          (square_size - pasted.height) // 2))
    processed = square.resize((28, 28), Image.Resampling.LANCZOS)

    # Resolve the mode once, then apply the resulting binary inversion choice.
    invert_applied = resolve_invert_mode(pil_image, invert)
    if invert_applied:
        processed = ImageOps.invert(processed)

    processed_uint8 = np.asarray(processed, dtype=np.uint8)
    pixels = processed_uint8.astype(np.float32) / 255.0
    return pixels.reshape((1, 28, 28, 1)), processed_uint8


def predict(pil_image: Image.Image, invert="auto"):
    """Run one inference and return labels, probabilities, and processed preview."""
    invert_applied = resolve_invert_mode(pil_image, invert)
    batch, processed = preprocess_image(pil_image, invert=invert_applied)
    probabilities = MODEL.predict(batch, verbose=0)[0]
    best_id = int(np.argmax(probabilities))
    top_ids = np.argsort(probabilities)[-3:][::-1]

    top3 = [
        {
            "label": CLASS_NAMES[index],
            "probability": float(probabilities[index]),
        }
        for index in top_ids
    ]
    processed_image = Image.fromarray(processed, mode="L")
    buffer = io.BytesIO()
    processed_image.save(buffer, format="PNG")
    encoded_preview = base64.b64encode(buffer.getvalue()).decode("ascii")

    return {
        "label": CLASS_NAMES[best_id],
        "confidence": float(probabilities[best_id]),
        "top3": top3,
        "probabilities": [
            {"label": CLASS_NAMES[index], "probability": float(probability)}
            for index, probability in enumerate(probabilities)
        ],
        "processed_image_base64": encoded_preview,
        "invert_applied": bool(invert_applied),
    }
