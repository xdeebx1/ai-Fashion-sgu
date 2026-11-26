"""Load Fashion-MNIST and prepare augmented TensorFlow data pipelines."""

from typing import NamedTuple

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split


# Map Fashion-MNIST label IDs to their human-readable class names.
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


class FashionMNISTData(NamedTuple):
    """Provide prepared arrays and datasets for all three data splits."""

    train_dataset: tf.data.Dataset
    validation_dataset: tf.data.Dataset
    test_dataset: tf.data.Dataset
    x_train: np.ndarray
    y_train: np.ndarray
    x_validation: np.ndarray
    y_validation: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def load_fashion_mnist(batch_size: int = 64, seed: int = 42) -> FashionMNISTData:
    """Load, split, normalize, and pipeline Fashion-MNIST images."""
    # Download the standard Fashion-MNIST training and test splits.
    (x_full_train, y_full_train), (x_test, y_test) = (
        tf.keras.datasets.fashion_mnist.load_data()
    )

    # Create a reproducible, class-stratified 54,000 / 6,000 train-validation split.
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_full_train,
        y_full_train,
        test_size=6000,
        random_state=seed,
        stratify=y_full_train,
    )

    # Scale pixels to [0, 1] as float32 and add the single-channel dimension.
    x_train = x_train.astype(np.float32) / 255.0
    x_validation = x_validation.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0
    x_train = x_train.reshape((-1, 28, 28, 1))
    x_validation = x_validation.reshape((-1, 28, 28, 1))
    x_test = x_test.reshape((-1, 28, 28, 1))

    # Keep augmentation in one training-only model so evaluation data stays unchanged.
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(0.03),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomFlip("horizontal"),
        ],
        name="training_augmentation",
    )

    # Shuffle training examples, augment them, then batch and prefetch for throughput.
    train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_dataset = train_dataset.shuffle(
        buffer_size=len(x_train),
        seed=seed,
        reshuffle_each_iteration=True,
    )
    train_dataset = train_dataset.map(
        lambda images, labels: (augmentation(images, training=True), labels),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    train_dataset = train_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    # Batch and prefetch validation and test examples without applying augmentation.
    validation_dataset = (
        tf.data.Dataset.from_tensor_slices((x_validation, y_validation))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    test_dataset = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Return both datasets and arrays for convenient downstream exploration.
    return FashionMNISTData(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        test_dataset=test_dataset,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        x_test=x_test,
        y_test=y_test,
    )
