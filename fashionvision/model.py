"""Define the Fashion-MNIST convolutional neural network."""

import tensorflow as tf


def build_cnn() -> tf.keras.Model:
    """Build and return a CNN from scratch for 28-by-28 grayscale images."""
    # Start with the one-channel Fashion-MNIST image shape.
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1), name="image"),
            # First convolution learns low-level edges and textures.
            tf.keras.layers.Conv2D(32, 3, padding="same", name="block1_conv1"),
            # Normalize activations to help stabilize and speed up optimization.
            tf.keras.layers.BatchNormalization(name="block1_bn1"),
            # Apply the non-linearity after batch normalization.
            tf.keras.layers.ReLU(name="block1_relu1"),
            # A second convolution expands the first block's visual features.
            tf.keras.layers.Conv2D(32, 3, padding="same", name="block1_conv2"),
            # Normalize the second convolution's activations.
            tf.keras.layers.BatchNormalization(name="block1_bn2"),
            # Keep the second convolution's non-linear feature responses.
            tf.keras.layers.ReLU(name="block1_relu2"),
            # Downsample the feature maps to reduce later computation.
            tf.keras.layers.MaxPooling2D(2, name="block1_pool"),
            # Drop some activations to reduce overfitting.
            tf.keras.layers.Dropout(0.25, name="block1_dropout"),
            # Learn a richer set of mid-level patterns in the second block.
            tf.keras.layers.Conv2D(64, 3, padding="same", name="block2_conv1"),
            # Normalize the second block's first convolution.
            tf.keras.layers.BatchNormalization(name="block2_bn1"),
            # Apply the non-linearity after normalization.
            tf.keras.layers.ReLU(name="block2_relu1"),
            # Refine the second block's feature maps.
            tf.keras.layers.Conv2D(64, 3, padding="same", name="block2_conv2"),
            # Normalize the second block's second convolution.
            tf.keras.layers.BatchNormalization(name="block2_bn2"),
            # Keep the second convolution's non-linear responses.
            tf.keras.layers.ReLU(name="block2_relu2"),
            # Further reduce spatial size and computational cost.
            tf.keras.layers.MaxPooling2D(2, name="block2_pool"),
            # Regularize the mid-level feature representation.
            tf.keras.layers.Dropout(0.25, name="block2_dropout"),
            # Extract high-level clothing shapes with 128 filters.
            tf.keras.layers.Conv2D(128, 3, padding="same", name="block3_conv1"),
            # Normalize high-level activations for stable optimization.
            tf.keras.layers.BatchNormalization(name="block3_bn1"),
            # Apply non-linearity to the high-level features.
            tf.keras.layers.ReLU(name="block3_relu1"),
            # Refine the high-level spatial feature maps.
            tf.keras.layers.Conv2D(128, 3, padding="same", name="block3_conv2"),
            # Normalize the final convolution's activations.
            tf.keras.layers.BatchNormalization(name="block3_bn2"),
            # Retain useful non-linear feature responses.
            tf.keras.layers.ReLU(name="block3_relu2"),
            # Reduce the remaining spatial dimensions.
            tf.keras.layers.MaxPooling2D(2, name="block3_pool"),
            # Regularize the last convolutional block.
            tf.keras.layers.Dropout(0.25, name="block3_dropout"),
            # Convert the final feature maps to a vector for classification.
            tf.keras.layers.Flatten(name="flatten"),
            # Combine the learned visual features for the class decision.
            tf.keras.layers.Dense(256, name="dense_features"),
            # Normalize the dense representation for stable learning.
            tf.keras.layers.BatchNormalization(name="dense_bn"),
            # Apply a non-linearity before regularization and classification.
            tf.keras.layers.ReLU(name="dense_relu"),
            # Strongly regularize the fully connected representation.
            tf.keras.layers.Dropout(0.5, name="dense_dropout"),
            # Return a probability distribution over the ten classes.
            tf.keras.layers.Dense(10, activation="softmax", name="class_probabilities"),
        ],
        name="fashion_mnist_cnn",
    )
    return model


if __name__ == "__main__":
    # Print the architecture summary when this module is run as a script.
    build_cnn().summary()
