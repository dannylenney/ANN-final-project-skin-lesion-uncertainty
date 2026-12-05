
"""Keras classification heads for pretrained image embeddings."""

import tensorflow as tf


def build_keras_head(input_dim: int, n_classes: int = 7) -> tf.keras.Model:
    """Build an MLP classifier for pretrained image embeddings.

    Args:
        input_dim: Dimensionality of the input embeddings.
        n_classes: Number of output classes.

    Returns:
        A compiled Keras model that outputs class probabilities.
    """
    inputs = tf.keras.Input(shape=(input_dim,), name="embeddings")

    x = tf.keras.layers.Dense(
        256, activation="relu", kernel_initializer="he_normal"
    )(inputs)
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Dense(
        128, activation="relu", kernel_initializer="he_normal"
    )(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(
        n_classes, activation="softmax", name="class_probabilities"
    )(x)

    model = tf.keras.Model(inputs, outputs, name="embedding_keras_head")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
