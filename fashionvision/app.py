"""Streamlit interface for Fashion-MNIST clothing image classification."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from data_loader import CLASS_NAMES


PAGE_DIRECTORY = Path(__file__).resolve().parent
MODEL_PATH = PAGE_DIRECTORY / "outputs" / "best_model.keras"


@st.cache_resource
def load_model():
    """Load the saved CNN once and reuse it across Streamlit reruns."""
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(pil_image: Image.Image, invert: bool = False):
    """Preprocess an uploaded image using the same 28x28 pipeline as training."""
    # Composite transparent and alpha-capable PNGs onto a white background.
    if pil_image.mode in ("RGBA", "LA") or "transparency" in pil_image.info:
        rgba = pil_image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        pil_image = Image.alpha_composite(background, rgba).convert("RGB")

    # Convert to grayscale and read a background color from the four corners.
    grayscale = pil_image.convert("L")
    width, height = grayscale.size
    corners = [
        grayscale.getpixel((0, 0)),
        grayscale.getpixel((width - 1, 0)),
        grayscale.getpixel((0, height - 1)),
        grayscale.getpixel((width - 1, height - 1)),
    ]
    corner_color = int(round(sum(corners) / len(corners)))

    # Pad to a square with the sampled background color without changing aspect.
    square = Image.new(
        "L",
        (max(width, height), max(width, height)),
        color=corner_color,
    )
    grayscale.thumbnail(
        (max(width, height), max(width, height)),
        Image.Resampling.LANCZOS,
    )
    paste_x = (square.width - grayscale.width) // 2
    paste_y = (square.height - grayscale.height) // 2
    square.paste(grayscale, (paste_x, paste_y))
    processed = square.resize((28, 28), Image.Resampling.LANCZOS)

    # Apply optional inversion for photos that have a light background.
    if invert:
        processed = ImageOps.invert(processed)

    # Match training data: float32 in [0, 1] and a single channel.
    pixels = np.asarray(processed, dtype=np.float32) / 255.0
    display_image = processed
    batch_array = pixels.reshape((1, 28, 28, 1))
    return batch_array, display_image


def draw_top_predictions(probabilities):
    """Draw a restrained horizontal bar chart for the top three predictions."""
    top_ids = np.argsort(probabilities)[-3:][::-1]
    names = [CLASS_NAMES[index] for index in top_ids]
    scores = [probabilities[index] * 100 for index in top_ids]

    figure, axis = plt.subplots(figsize=(6.2, 2.8))
    axis.barh(names[::-1], scores[::-1], color="#1F5F5B", height=0.55)
    axis.set_xlim(0, 100)
    axis.set_xlabel("Probability")
    axis.set_facecolor("#F5F5F1")
    figure.patch.set_facecolor("white")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_visible(False)
    axis.grid(axis="x", color="#E6E4DF", linewidth=0.8)
    axis.set_axisbelow(True)
    for position, score in enumerate(scores[::-1]):
        axis.text(score + 1.5, position, f"{score:.1f}%", va="center", fontsize=9)
    figure.tight_layout()
    return figure


def run_sanity_check():
    """Verify preprocessing and inference on 10 deterministic test images."""
    from data_loader import load_fashion_mnist

    np.random.seed(42)
    data = load_fashion_mnist(batch_size=64, seed=42)
    test_ids = np.random.choice(len(data.x_test), size=10, replace=False)
    model = load_model()
    correct = 0

    for test_id in test_ids:
        # Convert the normalized test array into a PIL image before preprocessing.
        raw_image = Image.fromarray(
            (data.x_test[test_id].squeeze() * 255).astype(np.uint8),
            mode="L",
        )
        batch, _ = preprocess_image(raw_image)
        predicted = int(np.argmax(model.predict(batch, verbose=0)[0]))
        true = int(data.y_test[test_id])
        correct += predicted == true
        print(
            f"True: {CLASS_NAMES[true]} | "
            f"Predicted: {CLASS_NAMES[predicted]}"
        )
    print(f"Sanity-check accuracy on 10 images: {correct / 10:.2%}")


def render_sidebar():
    """Render the plain-text project details and class list."""
    st.sidebar.markdown("### About")
    st.sidebar.markdown(
        '<div class="about-row"><strong>Dataset</strong><br>'
        "Fashion-MNIST (60,000 train / 10,000 test)</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        '<div class="about-row"><strong>Model</strong><br>'
        "CNN trained from scratch, 3 conv blocks, 586,986 parameters</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        '<div class="about-row"><strong>Test accuracy</strong><br>92.00%</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<div class="about-row"><strong>Classes</strong></div>',
                        unsafe_allow_html=True)
    st.sidebar.markdown(
        "<ul class='class-list'>" +
        "".join(f"<li>{name}</li>" for name in CLASS_NAMES) +
        "</ul>",
        unsafe_allow_html=True,
    )


def main():
    """Render the upload controls and prediction cards."""
    st.set_page_config(page_title="FashionVision", page_icon="FV", layout="wide")
    css_path = PAGE_DIRECTORY / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>",
                    unsafe_allow_html=True)

    st.markdown(
        '<header class="site-header"><h1 class="site-title">FashionVision</h1>'
        '<p class="site-description">Clothing image classification with a '
        "convolutional neural network trained on Fashion-MNIST.</p></header>",
        unsafe_allow_html=True,
    )
    render_sidebar()

    left_column, right_column = st.columns([5, 6], gap="large")
    with left_column:
        st.markdown('<p class="section-label">INPUT</p>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Choose an image",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
        )
        invert = st.checkbox("Invert colors")
        st.caption(
            "Use for photos with a light background. The model was trained on "
            "light items on a dark background."
        )
        st.caption(
            "Tip: a single item, centered, on a plain background works best."
        )

        if uploaded:
            original = Image.open(uploaded)
            st.markdown(
                '<div class="image-card">',
                unsafe_allow_html=True,
            )
            st.image(original, use_container_width=True)
            st.markdown(
                '<div class="image-caption">Original</div></div>',
                unsafe_allow_html=True,
            )

    with right_column:
        st.markdown('<p class="section-label">RESULT</p>', unsafe_allow_html=True)
        if not uploaded:
            st.markdown(
                '<div class="card"><p class="card-body">'
                "Upload an image to see the prediction.</p></div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p class="limitation">Known limitation: Shirt is the hardest '
                "class (F1 0.75); it is often confused with T-shirt/top, "
                "Coat and Pullover.</p>",
                unsafe_allow_html=True,
            )
            return

        if not MODEL_PATH.exists():
            st.error("Saved model not found: ./outputs/best_model.keras")
            return

        batch, display_image = preprocess_image(original, invert=invert)
        probabilities = load_model().predict(batch, verbose=0)[0]
        top_id = int(np.argmax(probabilities))
        confidence = float(probabilities[top_id])

        st.markdown(
            '<div class="card"><p class="predicted-name">'
            f"{CLASS_NAMES[top_id]}</p>"
            f'<p class="confidence-text">Confidence: {confidence:.1%}</p>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.progress(min(max(confidence, 0.0), 1.0))

        with st.container(border=True):
            st.markdown(
                '<p class="section-label">TOP 3 PREDICTIONS</p>',
                unsafe_allow_html=True,
            )
            st.pyplot(draw_top_predictions(probabilities), clear_figure=True)

        with st.container(border=True):
            st.markdown(
                '<p class="section-label">WHAT THE MODEL SEES</p>',
                unsafe_allow_html=True,
            )
            st.image(
                display_image.resize((200, 200), Image.Resampling.NEAREST),
                width=200,
            )
            st.markdown(
                '<div class="image-caption">28 x 28 grayscale input</div>',
                unsafe_allow_html=True,
            )

        if confidence < 0.60:
            st.markdown(
                '<div class="low-confidence">Low confidence. Try a clearer image '
                "with a plain background.</div>",
                unsafe_allow_html=True,
            )

        st.markdown(
            '<p class="limitation">Known limitation: Shirt is the hardest '
            "class (F1 0.75); it is often confused with T-shirt/top, "
            "Coat and Pullover.</p>",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
