"""Tests for src/cnn_models.py (no training, no downloaded weights)."""

import numpy as np
import tensorflow as tf

from src.cnn_models import (
    STAGE2_FIRST_LAYER,
    SCRATCH_FILTERS,
    build_efficientnet,
    build_scratch_cnn,
    freeze_base,
    unfreeze_top,
)


def test_output_shape_and_rows_sum_to_one():
    model = build_scratch_cnn(input_size=64)
    probs = model(np.random.default_rng(0).random((3, 64, 64, 3), dtype=np.float32)).numpy()
    assert probs.shape == (3, 7)
    assert np.allclose(probs.sum(axis=1), 1, atol=1e-5)


def test_no_normalization_layers():
    model = build_scratch_cnn(input_size=64)
    assert not any("Normalization" in type(layer).__name__ for layer in model.layers)


def test_conv_blocks_and_head():
    model = build_scratch_cnn(input_size=224)
    convs = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)]
    assert [conv.filters for conv in convs] == SCRATCH_FILTERS == [32, 64, 128, 256, 256]
    assert all(conv.kernel_size == (3, 3) for conv in convs)
    pooled = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D)]
    assert pooled[0].input.shape[1:3] == (7, 7)
    assert [layer.rate for layer in model.layers if isinstance(layer, tf.keras.layers.Dropout)] == [0.3]


def efficientnet():
    """EfficientNetB0 without pretrained weights, so tests download nothing."""
    return build_efficientnet(weights=None)


def test_efficientnet_base_gets_0_255():
    model = efficientnet()
    images = np.random.default_rng(0).random((2, 224, 224, 3), dtype=np.float32)  # 0-1, like make_dataset
    scaled = tf.keras.Model(model.input, model.get_layer("to_0_255").output)(images).numpy()
    assert np.allclose(scaled, images * 255, atol=1e-3)
    assert scaled.max() > 1
    # The base's own preprocessing (which expects 0-255) comes right after.
    assert model.layers[1].name == "to_0_255"
    assert model.get_layer("rescaling").input is model.get_layer("to_0_255").output


def test_efficientnet_top_conv_reachable_for_grad_cam():
    model = efficientnet()
    top_conv = model.get_layer("top_conv")
    assert isinstance(top_conv, tf.keras.layers.Conv2D)
    grad_model = tf.keras.Model(model.input, [top_conv.output, model.output])
    feature_map, probs = grad_model(np.zeros((1, 224, 224, 3), dtype=np.float32))
    assert feature_map.shape == (1, 7, 7, 1280) and probs.shape == (1, 7)


def test_efficientnet_head_matches_scratch_cnn():
    model = efficientnet()
    pool, dropout, dense = model.layers[-3:]
    assert isinstance(pool, tf.keras.layers.GlobalAveragePooling2D)
    assert isinstance(dropout, tf.keras.layers.Dropout) and dropout.rate == 0.3
    assert dense.units == 7 and dense.activation.__name__ == "softmax"
    probs = model(np.random.default_rng(0).random((2, 224, 224, 3), dtype=np.float32)).numpy()
    assert np.allclose(probs.sum(axis=1), 1, atol=1e-5)


def test_freeze_and_unfreeze_stages():
    model = efficientnet()
    freeze_base(model)  # stage 1: only the head's Dense layer has trainable weights
    assert [w.name for w in model.trainable_weights] == ["kernel", "bias"]
    unfreeze_top(model)  # stage 2
    names = [layer.name for layer in model.layers]
    first = names.index(STAGE2_FIRST_LAYER)
    batch_norms = [l for l in model.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    assert batch_norms and not any(l.trainable for l in batch_norms)
    assert not any(l.trainable for l in model.layers[:first] if l.weights)
    assert model.get_layer(STAGE2_FIRST_LAYER).trainable and model.get_layer("top_conv").trainable
