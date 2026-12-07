"""Tests for src/occlusion_models.py (tiny Keras heads, fake encoders, no downloads)."""

import numpy as np
import pytest
import tensorflow as tf

from src.explain import occlusion_map
from src.occlusion_models import make_predictors

torch = pytest.importorskip("torch")


def tiny_head(input_shape):
    """A small softmax model with the given input shape (an image or an embedding)."""
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Flatten()(inputs)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(7, activation="softmax")(x))


class FakeEncoder:
    """Stands in for BiomedCLIP and MONET: the embedding is the mean of each channel."""

    def __init__(self):
        self.seen = []

    def preprocess(self, pil_image):  # BiomedCLIP style: one PIL image -> tensor
        self.seen.append(np.asarray(pil_image))
        return torch.tensor(np.asarray(pil_image), dtype=torch.float32).permute(2, 0, 1)

    def processor(self, images, return_tensors):  # MONET style: list of PIL images -> dict
        assert return_tensors == "pt"
        return {"pixel_values": torch.stack([self.preprocess(image) for image in images])}

    def encode_image(self, pixel_values):
        return pixel_values.mean(dim=(2, 3))

    def get_image_features(self, pixel_values):
        return self.encode_image(pixel_values)


@pytest.fixture
def predictors():
    encoder = FakeEncoder()
    heads = {"scratch_cnn": tiny_head((8, 8, 3)), "imagenet_cnn": tiny_head((8, 8, 3)),
             "biomedclip": tiny_head((3,)), "monet": tiny_head((3,))}
    return make_predictors(heads, biomedclip=(encoder.preprocess, encoder, "cpu"),
                           monet=(encoder.processor, encoder, "cpu")), encoder


def test_all_four_return_probabilities(predictors):
    predict, _ = predictors
    images = np.random.default_rng(0).random((2, 8, 8, 3), dtype=np.float32)
    assert list(predict) == ["scratch_cnn", "imagenet_cnn", "biomedclip", "monet"]
    for fn in predict.values():
        probs = fn(images)
        assert probs.shape == (2, 7)
        assert np.allclose(probs.sum(axis=1), 1, atol=1e-5)


def test_encoders_get_8_bit_images(predictors):
    predict, encoder = predictors
    predict["biomedclip"](np.ones((1, 8, 8, 3), dtype=np.float32))
    assert encoder.seen[-1].dtype == np.uint8 and encoder.seen[-1].max() == 255


def test_encoders_are_optional():
    heads = {"scratch_cnn": tiny_head((8, 8, 3)), "imagenet_cnn": tiny_head((8, 8, 3))}
    assert list(make_predictors(heads)) == ["scratch_cnn", "imagenet_cnn"]


def test_works_with_occlusion_map(predictors):
    predict, _ = predictors
    image = np.random.default_rng(1).random((8, 8, 3), dtype=np.float32)
    heatmap = occlusion_map(predict["monet"], image, patch=4, stride=4)
    assert heatmap.shape == (8, 8) and 0 <= heatmap.min() and heatmap.max() <= 1


def test_check_completed_allows_a_partial_run():
    from src.occlusion_models import check_completed
    status = {"completed": {"scratch_cnn": ["A"], "monet": []}}
    assert check_completed(status, ["A", "B", "C"], ["scratch_cnn", "imagenet_cnn", "monet"]) == \
        {"scratch_cnn": 1, "imagenet_cnn": 0, "monet": 0}


def test_check_completed_rejects_ids_outside_the_sample():
    from src.occlusion_models import check_completed
    with pytest.raises(ValueError, match="not in the sample"):
        check_completed({"completed": {"monet": ["A", "Z"]}}, ["A", "B"], ["monet"])
    with pytest.raises(ValueError, match="twice"):
        check_completed({"completed": {"monet": ["A", "A"]}}, ["A", "B"], ["monet"])
