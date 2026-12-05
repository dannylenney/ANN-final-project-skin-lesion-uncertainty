"""Keras classification heads for pretrained image embeddings."""

import numpy as np
import tensorflow as tf

from src.data import CLASSES
from src.training import (
    set_seed,
    class_weights,
    train_model,
    save_predictions,
)


def build_keras_head(input_dim: int, n_classes: int = 7) -> tf.keras.Model:
    """Build an uncompiled MLP classifier for pretrained image embeddings."""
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

    return tf.keras.Model(inputs, outputs, name="embedding_keras_head")



def train_head(
    model_name,
    train_embeddings,
    train_labels,
    val_embeddings,
    val_labels,
    val_image_ids,
    seed=0,
    batch_size=256,
    lr=0.001,
    epochs=50,
    patience=10,
    out_dir=None,
):
    """Train an MLP head on frozen embeddings and save validation predictions."""

    train_embeddings = np.asarray(train_embeddings, dtype=np.float32)
    val_embeddings = np.asarray(val_embeddings, dtype=np.float32)

    train_labels = list(train_labels)
    val_labels = list(val_labels)
    val_image_ids = list(val_image_ids)

    if train_embeddings.ndim != 2 or val_embeddings.ndim != 2:
        raise ValueError("Embeddings must be 2D arrays.")

    if train_embeddings.shape[1] != val_embeddings.shape[1]:
        raise ValueError("Embedding widths must match.")

    if not np.isfinite(train_embeddings).all() or not np.isfinite(val_embeddings).all():
        raise ValueError("Embeddings contain non-finite values.")

    if len(train_embeddings) != len(train_labels):
        raise ValueError("Training embeddings and labels must have equal lengths.")

    if not (len(val_embeddings) == len(val_labels) == len(val_image_ids)):
        raise ValueError("Validation embeddings, labels, and IDs must have equal lengths.")

    class_to_index = {name: index for index, name in enumerate(CLASSES)}

    try:
        y_train = np.array([class_to_index[label] for label in train_labels])
        y_val = np.array([class_to_index[label] for label in val_labels])
    except KeyError as exc:
        raise ValueError(f"Unknown class label: {exc.args[0]}") from exc

    weights = class_weights(train_labels)

    set_seed(seed)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((train_embeddings, y_train))
        .shuffle(len(train_embeddings), seed=seed, reshuffle_each_iteration=True)
        .batch(batch_size)
    )

    val_ds = tf.data.Dataset.from_tensor_slices((val_embeddings, y_val)).batch(
        batch_size
    )

    model = build_keras_head(
        input_dim=train_embeddings.shape[1],
        n_classes=len(CLASSES),
    )

    history = train_model(
        model,
        train_ds,
        val_ds,
        class_weight=weights,
        seed=seed,
        lr=lr,
        epochs=epochs,
        patience=patience,
    )

    probabilities = model.predict(val_ds, verbose=0)

    prediction_path = save_predictions(
        model_name,
        seed,
        "val",
        val_image_ids,
        val_labels,
        probabilities,
        out_dir=out_dir,
    )

    return model, history, prediction_path