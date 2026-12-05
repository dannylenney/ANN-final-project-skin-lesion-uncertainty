
"""Tests for Keras classification heads."""

import numpy as np
import tensorflow as tf

from src.heads import build_keras_head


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


def test_build_keras_head_is_compiled():
    model = build_keras_head(input_dim=768, n_classes=7)

    assert model.optimizer is not None
    assert model.loss == "sparse_categorical_crossentropy"
