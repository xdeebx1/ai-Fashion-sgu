"""Run a 10-image sanity check against the saved Fashion-MNIST model."""

import numpy as np

from inference import CLASS_NAMES, MODEL, preprocess_image


def main():
    """Pass 10 deterministic test images through the real preprocessing and model."""
    from pathlib import Path
    import sys

    # Add the project directory so the existing data loader can be imported.
    project_directory = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_directory))
    from data_loader import load_fashion_mnist

    np.random.seed(42)
    data = load_fashion_mnist(batch_size=64, seed=42)
    test_ids = np.random.choice(len(data.x_test), size=10, replace=False)
    correct = 0

    for test_id in test_ids:
        from PIL import Image

        # Convert a normalized test array to a PIL image before exact preprocessing.
        pil_image = Image.fromarray(
            (data.x_test[test_id].squeeze() * 255).astype(np.uint8),
            mode="L",
        )
        batch, _ = preprocess_image(pil_image)
        predicted_id = int(np.argmax(MODEL.predict(batch, verbose=0)[0]))
        true_id = int(data.y_test[test_id])
        correct += predicted_id == true_id
        print(
            f"True: {CLASS_NAMES[true_id]} | "
            f"Predicted: {CLASS_NAMES[predicted_id]}"
        )

    print(f"Sanity-check accuracy on 10 images: {correct / 10:.2%}")


if __name__ == "__main__":
    main()
