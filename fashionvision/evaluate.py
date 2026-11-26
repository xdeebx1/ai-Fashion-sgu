"""Evaluate the saved Fashion-MNIST CNN and produce reporting artifacts."""

from pathlib import Path

import matplotlib

# Use a headless plotting backend so evaluation can run in a terminal session.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from data_loader import CLASS_NAMES, load_fashion_mnist


def save_confusion_matrices(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    raw_output_path: Path,
    normalized_output_path: Path,
) -> np.ndarray:
    """Save raw-count and row-normalized confusion-matrix heatmaps."""
    # Count actual-vs-predicted combinations across all test examples.
    matrix = confusion_matrix(true_labels, predicted_labels, labels=range(10))

    # Plot raw counts to show how many examples fall in each matrix cell.
    figure, axis = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar_kws={"label": "Number of images"},
        ax=axis,
    )
    axis.set_title("Fashion-MNIST Confusion Matrix")
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    figure.tight_layout()
    figure.savefig(raw_output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)

    # Normalize each row by its true-class support to show percentages per row.
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized_matrix = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_totals != 0,
    )
    figure, axis = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        normalized_matrix,
        annot=True,
        fmt=".1%",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar_kws={"label": "Percentage of true class"},
        ax=axis,
    )
    axis.set_title("Fashion-MNIST Normalized Confusion Matrix")
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    figure.tight_layout()
    figure.savefig(normalized_output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return matrix


def print_most_confused_pairs(matrix: np.ndarray, limit: int = 5) -> None:
    """Print the off-diagonal true/predicted class pairs with largest counts."""
    # A copy prevents the diagonal entries from affecting off-diagonal sorting.
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)

    # Sort populated class pairs by count, descending, and print the requested limit.
    confused_pairs = []
    for true_id in range(10):
        for predicted_id in range(10):
            if true_id != predicted_id:
                confused_pairs.append(
                    (int(off_diagonal[true_id, predicted_id]), true_id, predicted_id)
                )
    confused_pairs.sort(key=lambda item: item[0], reverse=True)

    print("\nTop 5 confused class pairs:")
    for rank, (count, true_id, predicted_id) in enumerate(
        confused_pairs[:limit], start=1
    ):
        print(
            f"{rank}. {CLASS_NAMES[true_id]} -> {CLASS_NAMES[predicted_id]}: "
            f"{count} images"
        )


def save_misclassified_grid(
    images: np.ndarray,
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    output_path: Path,
) -> None:
    """Save up to 16 misclassified test images in a four-by-four grid."""
    # Find all incorrect predictions and keep only the first 16 for readability.
    misclassified_ids = np.flatnonzero(true_labels != predicted_labels)
    selected_ids = misclassified_ids[:16]

    figure, axes = plt.subplots(4, 4, figsize=(10, 10))
    for axis, test_id in zip(axes.flat, selected_ids):
        # Remove the channel dimension for grayscale display.
        axis.imshow(images[test_id].squeeze(), cmap="gray")
        axis.set_title(
            f"True: {CLASS_NAMES[int(true_labels[test_id])]}\n"
            f"Pred: {CLASS_NAMES[int(predicted_labels[test_id])]}",
            fontsize=9,
        )
        axis.axis("off")

    # Blank out unused subplots if fewer than 16 examples were misclassified.
    for axis in axes.flat[len(selected_ids):]:
        axis.axis("off")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_f1_chart(report: dict, output_path: Path) -> None:
    """Save a bar chart comparing F1 scores across the ten Fashion-MNIST classes."""
    # Extract only the per-class F1 values and retain the display class order.
    class_f1_scores = [report[class_name]["f1-score"] for class_name in CLASS_NAMES]
    figure, axis = plt.subplots(figsize=(12, 6))
    colors = plt.cm.viridis(np.linspace(0.25, 0.85, len(CLASS_NAMES)))
    bars = axis.bar(CLASS_NAMES, class_f1_scores, color=colors)
    axis.set_title("Per-Class F1 Scores")
    axis.set_xlabel("Class")
    axis.set_ylabel("F1-score")
    axis.set_ylim(0.0, 1.0)
    axis.tick_params(axis="x", rotation=45)
    axis.grid(axis="y", alpha=0.3)

    # Annotate every bar to make small differences easy to inspect.
    for bar, score in zip(bars, class_f1_scores):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{score:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Load the saved model, predict test images, and save evaluation reports."""
    # Use a CPU-only view of TensorFlow and retain only the saved model artifacts.
    tf.config.set_visible_devices([], "GPU")

    project_directory = Path(__file__).resolve().parent
    output_directory = project_directory / "outputs"
    output_directory.mkdir(parents=True, exist_ok=True)

    # Load the unaugmented test pipeline plus its normalized NumPy arrays.
    data = load_fashion_mnist(batch_size=64, seed=42)

    # Restore the checkpoint without retraining or modifying model weights.
    model = tf.keras.models.load_model(output_directory / "best_model.keras")

    # Predict probabilities for all 10,000 test images and choose the largest class.
    probabilities = model.predict(data.x_test, batch_size=64, verbose=0)
    predicted_labels = np.argmax(probabilities, axis=1)
    true_labels = data.y_test.astype(np.int64)

    # Print the overall held-out accuracy from predicted versus true labels.
    overall_accuracy = np.mean(predicted_labels == true_labels)
    print(f"\nOverall test accuracy: {overall_accuracy:.4f} ({overall_accuracy:.2%})")

    # Build the detailed per-class report and print it in a readable text format.
    report = classification_report(
        true_labels,
        predicted_labels,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    printed_report = classification_report(
        true_labels,
        predicted_labels,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    print("\nPer-class classification report:")
    print(printed_report)

    # Save the human-readable report exactly as it was printed.
    text_report_path = output_directory / "classification_report.txt"
    text_report_path.write_text(printed_report, encoding="utf-8")

    # Convert the report dictionary into a CSV where each row is a class or summary.
    report_frame = pd.DataFrame(report).transpose()
    report_frame.index.name = "class"
    report_csv_path = output_directory / "classification_report.csv"
    report_frame.to_csv(report_csv_path)

    # Create both confusion-matrix variants and return the raw matrix for pair analysis.
    confusion_matrix_path = output_directory / "confusion_matrix.png"
    normalized_confusion_matrix_path = (
        output_directory / "confusion_matrix_normalized.png"
    )
    matrix = save_confusion_matrices(
        true_labels,
        predicted_labels,
        confusion_matrix_path,
        normalized_confusion_matrix_path,
    )
    print_most_confused_pairs(matrix)

    # Save visual summaries for classification errors and per-class F1 performance.
    save_misclassified_grid(
        data.x_test,
        true_labels,
        predicted_labels,
        output_directory / "misclassified.png",
    )
    save_f1_chart(report, output_directory / "f1_per_class.png")

    print(f"\nSaved classification report: {text_report_path}")
    print(f"Saved classification CSV: {report_csv_path}")
    print(f"Saved raw confusion matrix: {confusion_matrix_path}")
    print(f"Saved normalized confusion matrix: {normalized_confusion_matrix_path}")
    print(f"Saved misclassified grid: {output_directory / 'misclassified.png'}")
    print(f"Saved F1 chart: {output_directory / 'f1_per_class.png'}")


if __name__ == "__main__":
    # Run evaluation only when this script is executed directly.
    main()
