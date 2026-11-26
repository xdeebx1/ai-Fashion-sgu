"""Train the Fashion-MNIST CNN and save its best model and training plots."""

import json
import time
from pathlib import Path

import matplotlib

# Select a non-interactive backend so training can save plots without a UI.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


class EpochDurationReporter(tf.keras.callbacks.Callback):
    """Report each epoch duration and flag epochs longer than two minutes."""

    def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
        # Record the start time so the matching epoch end can report its duration.
        self.epoch_started_at = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        # Measure actual wall-clock duration for the completed training epoch.
        duration_seconds = time.perf_counter() - self.epoch_started_at
        print(f"Epoch duration: {duration_seconds:.1f} seconds")
        if duration_seconds > 120:
            print(
                "WARNING: This epoch took over two minutes; "
                "consider reducing the model size for faster CPU training."
            )


def save_training_curves(history: dict[str, list[float]], output_path: Path) -> None:
    """Save loss and accuracy histories as two side-by-side plots."""
    # Plot training and validation loss in the first panel.
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(12, 5))
    epochs = range(1, len(history["loss"]) + 1)
    loss_axis.plot(epochs, history["loss"], label="Train loss")
    loss_axis.plot(epochs, history["val_loss"], label="Validation loss")
    loss_axis.set_title("Loss")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Loss")
    loss_axis.legend()
    loss_axis.grid(True, alpha=0.3)

    # Plot training and validation accuracy in the second panel.
    accuracy_axis.plot(epochs, history["accuracy"], label="Train accuracy")
    accuracy_axis.plot(epochs, history["val_accuracy"], label="Validation accuracy")
    accuracy_axis.set_title("Accuracy")
    accuracy_axis.set_xlabel("Epoch")
    accuracy_axis.set_ylabel("Accuracy")
    accuracy_axis.legend()
    accuracy_axis.grid(True, alpha=0.3)

    # Write the completed figure to disk and release plotting resources.
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Set up reproducible CPU training, persist results, and test once."""
    # Hide accelerators so all model computations run on the CPU.
    tf.config.set_visible_devices([], "GPU")

    # Seed NumPy and TensorFlow random operations for reproducibility.
    np.random.seed(42)
    tf.random.set_seed(42)

    # Import the project's prepared datasets after configuring the runtime.
    from data_loader import load_fashion_mnist
    from model import build_cnn

    # Resolve all result paths relative to this script, not the shell directory.
    output_directory = Path(__file__).resolve().parent / "outputs"
    output_directory.mkdir(parents=True, exist_ok=True)
    best_model_path = output_directory / "best_model.keras"
    history_path = output_directory / "history.json"
    curves_path = output_directory / "training_curves.png"

    # Load the augmented training pipeline and unaugmented validation and test data.
    data = load_fashion_mnist(batch_size=64, seed=42)

    # Build and compile the CNN using sparse labels and the requested optimizer.
    model = build_cnn()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Save the best validation-accuracy checkpoint and stop on stale validation loss.
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor="val_accuracy",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
        ),
        EpochDurationReporter(),
    ]

    # Train for up to 30 epochs while monitoring the validation pipeline.
    training_history = model.fit(
        data.train_dataset,
        validation_data=data.validation_dataset,
        epochs=30,
        callbacks=callbacks,
    )

    # Convert metric values to standard Python floats for portable JSON output.
    serializable_history = {
        metric: [float(value) for value in values]
        for metric, values in training_history.history.items()
    }
    with history_path.open("w", encoding="utf-8") as history_file:
        json.dump(serializable_history, history_file, indent=2)

    # Save the loss and accuracy curves from the recorded training history.
    save_training_curves(serializable_history, curves_path)

    # Evaluate the final restored model on the held-out test data exactly once.
    test_loss, test_accuracy = model.evaluate(data.test_dataset, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Saved best model to: {best_model_path}")
    print(f"Saved training history to: {history_path}")
    print(f"Saved training curves to: {curves_path}")


if __name__ == "__main__":
    # Execute model training only when this file is run directly.
    main()
