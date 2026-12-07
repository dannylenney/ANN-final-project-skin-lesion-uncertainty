"""Tests for src/gallery.py (fake probabilities and images)."""

import matplotlib.image as mpimg
import numpy as np

from src.data import CLASSES
from src.gallery import plot_heatmap_rows, plot_unsure_gallery, select_unsure


def fake_stacks(n_images=28, seed=0):
    """4 models x 3 seeds of random probabilities, 4 images per class."""
    rng = np.random.default_rng(seed)
    stacks = {}
    for model in ["a", "b", "c", "d"]:
        logits = rng.normal(size=(3, n_images, 7))
        stacks[model] = np.exp(logits) / np.exp(logits).sum(axis=2, keepdims=True)
    labels = np.repeat(CLASSES, n_images // 7)
    ids = np.array([f"ISIC_{i:07d}" for i in range(n_images)])
    return stacks, labels, ids, np.array([f"HAM_{i:07d}" for i in range(n_images)])  # one photo per lesion


def test_picks_most_doubtful_per_class():
    stacks, labels, ids, lesions = fake_stacks()
    table = select_unsure(stacks, labels, ids, lesions, n=3)
    ensemble = np.concatenate(list(stacks.values())).mean(axis=0)
    doubt = 1 - ensemble.max(axis=1)
    assert len(table) == 21 and table["label"].tolist() == list(np.repeat(CLASSES, 3))
    for name in CLASSES:
        rows = np.flatnonzero(labels == name)
        expected = ids[rows[np.argsort(-doubt[rows])[:3]]]
        assert table.query("label == @name")["image_id"].tolist() == list(expected)
    assert np.allclose(table["doubt"], doubt[[list(ids).index(i) for i in table["image_id"]]])
    assert table["rank"].tolist() == [1, 2, 3] * 7


def test_one_photo_per_lesion():
    stacks, labels, ids, lesions = fake_stacks()
    doubt = 1 - np.concatenate(list(stacks.values())).mean(axis=0).max(axis=1)
    mel = np.flatnonzero(labels == "mel")
    order = mel[np.argsort(-doubt[mel])]
    lesions[order[1]] = lesions[order[0]]  # the two most doubtful mel photos show one lesion
    picked = select_unsure(stacks, labels, ids, lesions, n=3).query("label == 'mel'")["image_id"].tolist()
    assert picked == list(ids[[order[0], order[2], order[3]]])


def test_columns_and_seed_averaged_model_predictions():
    stacks, labels, ids, lesions = fake_stacks()
    table = select_unsure(stacks, labels, ids, lesions, n=1)
    assert list(table.columns) == ["image_id", "lesion_id", "label", "rank", "a_pred", "a_top_prob", "b_pred", "b_top_prob",
                                   "c_pred", "c_top_prob", "d_pred", "d_top_prob", "ensemble_pred", "doubt"]
    row = list(ids).index(table["image_id"][0])
    assert table["a_top_prob"][0] == stacks["a"].mean(axis=0)[row].max()
    assert table["a_pred"][0] == CLASSES[stacks["a"].mean(axis=0)[row].argmax()]


def test_plots_are_800_px_wide(tmp_path):
    stacks, labels, ids, lesions = fake_stacks()
    table = select_unsure(stacks, labels, ids, lesions, n=3)
    images = np.random.default_rng(0).random((21, 32, 32, 3))
    plot_unsure_gallery(images, table, tmp_path / "gallery.png")
    maps = {"A": np.random.default_rng(1).random((7, 32, 32)), "B": np.zeros((7, 32, 32))}
    plot_heatmap_rows(images[:7], list(CLASSES), maps, tmp_path / "rows.png", title="t")
    for name in ["gallery.png", "rows.png"]:
        assert mpimg.imread(tmp_path / name).shape[1] == 800
