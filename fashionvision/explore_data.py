"""Print Fashion-MNIST split statistics and save a labeled image grid."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_loader import CLASS_NAMES, load_fashion_mnist


def print_split_summary(name: str, labels: np.ndarray) -> None:
    """Print the number of examples and per-class counts for one split."""
    # Count every label ID, including any class with zero examples in a split.
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    print(f"\n{name}: {len(labels):,} images")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_name}: {counts[class_id]:,}")


def save_sample_grid(images: np.ndarray, labels: np.ndarray, output_path: Path) -> None:
    """Save the first 25 images in a five-row, five-column labeled grid."""
    # Create a fixed-size sample grid from the test split for easy inspection.
    figure, axes = plt.subplots(5, 5, figsize=(10, 10))
    for index, axis in enumerate(axes.flat):
        axis.imshow(images[index].squeeze(), cmap="gray")
        axis.set_title(CLASS_NAMES[int(labels[index])], fontsize=9)
        axis.axis("off")

    # Save the figure and close it so the script can exit without a UI window.
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Load the data, report split distributions, and write the sample plot."""
    # Prepare the data once so the reported splits match the displayed samples.
    data = load_fashion_mnist()
    print_split_summary("Train", data.y_train)
    print_split_summary("Validation", data.y_validation)
    print_split_summary("Test", data.y_test)

    # Store output next to this script, independent of the caller's working folder.
    output_path = Path(__file__).resolve().parent / "outputs" / "samples.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_sample_grid(data.x_test, data.y_test, output_path)
    print(f"\nSaved sample grid to: {output_path}")


if __name__ == "__main__":
    # Run the exploration workflow when this file is executed directly.
    main()
