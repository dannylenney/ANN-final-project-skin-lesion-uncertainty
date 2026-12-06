
"""Tests for Keras classification heads."""

import numpy as np
import pandas as pd
import tensorflow as tf

from src.data import CLASSES
from src.heads import build_keras_head, train_head


def test_build_keras_head_output_shape():
    model = build_keras_head(input_dim=512, n_classes=7)

    assert model.input_shape == (None, 512)
    assert model.output_shape == (None, 7)


def test_build_keras_head_outputs_probabilities():
    model = build_keras_head(input_dim=512, n_classes=7)
    embeddings = np.random.default_rng(0).random((4, 512)).astype(np.float32)

    predictions = model.predict(embeddings, verbose=0)

    assert predictions.shape == (4, 7)
    assert np.all(np.isfinite(predictions))
    assert np.all(predictions >= 0)
    assert np.all(predictions <= 1)
    assert np.allclose(predictions.sum(axis=1), 1.0, atol=1e-6)


def test_build_keras_head_is_not_compiled():
    model = build_keras_head(input_dim=768, n_classes=7)

    assert not hasattr(model, "optimizer")


def test_train_head_saves_validation_predictions(tmp_path):
    rng = np.random.default_rng(0)

    train_embeddings = rng.normal(size=(7, 8)).astype(np.float32)
    val_embeddings = rng.normal(size=(7, 8)).astype(np.float32)

    train_labels = CLASSES.copy()
    val_labels = CLASSES.copy()
    val_image_ids = [f"image_{i}" for i in range(7)]

    model, history, prediction_path = train_head(
        model_name="test_head",
        train_embeddings=train_embeddings,
        train_labels=train_labels,
        val_embeddings=val_embeddings,
        val_labels=val_labels,
        val_image_ids=val_image_ids,
        seed=0,
        batch_size=7,
        epochs=1,
        patience=1,
        out_dir=tmp_path,
    )

    predictions = pd.read_csv(prediction_path)

    assert prediction_path.name == "test_head_seed0_val.csv"
    assert len(predictions) == 7
    assert predictions["image_id"].tolist() == val_image_ids
    assert predictions["label"].tolist() == val_labels
    assert predictions.shape[1] == 9
    assert np.allclose(
        predictions[[f"p_{name}" for name in CLASSES]].sum(axis=1),
        1.0,
        atol=1e-5,
    )


def test_train_head_rejects_mismatched_training_lengths(tmp_path):
    with np.testing.assert_raises(ValueError):
        train_head(
            model_name="test_head",
            train_embeddings=np.zeros((7, 8), dtype=np.float32),
            train_labels=CLASSES[:6],
            val_embeddings=np.zeros((7, 8), dtype=np.float32),
            val_labels=CLASSES,
            val_image_ids=[f"image_{i}" for i in range(7)],
            out_dir=tmp_path,
        )