"""Tests for src/explain.py (tiny models, weights=None, nothing downloaded)."""

import numpy as np
import pytest
import tensorflow as tf

from src.cnn_models import build_efficientnet, build_scratch_cnn
from src.explain import (
    grad_cam,
    grad_cam_batches,
    last_conv_layer,
    pick_examples,
    plot_grad_cam_examples,
    upsample_heatmap,
)

IMAGES = np.random.default_rng(0).random((3, 64, 64, 3), dtype=np.float32)


def check_heatmaps(heatmaps, shape):
    assert heatmaps.shape == shape
    assert np.isfinite(heatmaps).all() and heatmaps.min() >= 0 and heatmaps.max() <= 1
    for heatmap in heatmaps:  # each map is scaled so its peak is 1 (or it is all zero)
        assert heatmap.max() == pytest.approx(1) or heatmap.max() == 0


def test_last_conv_layer():
    scratch = build_scratch_cnn(input_size=64)
    assert last_conv_layer(scratch) == [l.name for l in scratch.layers if isinstance(l, tf.keras.layers.Conv2D)][-1]
    assert last_conv_layer(build_efficientnet(input_size=64, weights=None)) == "top_conv"


def test_grad_cam_scratch_cnn_shape_and_range():
    model = build_scratch_cnn(input_size=64)
    check_heatmaps(grad_cam(model, IMAGES, last_conv_layer(model)), (3, 4, 4))  # 64 / 2**4
    check_heatmaps(grad_cam(model, IMAGES, last_conv_layer(model), class_index=4), (3, 4, 4))


def test_grad_cam_efficientnet_shape_and_range():
    model = build_efficientnet(input_size=64, weights=None)
    check_heatmaps(grad_cam(model, IMAGES, "top_conv"), (3, 2, 2))  # 64 / 32


def corner_model():
    """A model that only sees the top-left 16x16 corner of a 32x32 image."""
    mask = np.zeros((1, 32, 32, 1), dtype=np.float32)
    mask[:, :16, :16] = 1
    inputs = tf.keras.Input(shape=(32, 32, 3))
    x = tf.keras.layers.Lambda(lambda images: images * mask)(inputs)
    x = tf.keras.layers.Conv2D(4, 3, padding="same", use_bias=False, activation="relu", name="conv",
                               kernel_initializer=tf.keras.initializers.Constant(0.1))(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax", kernel_initializer=tf.keras.initializers.Constant(1.0))(x)
    return tf.keras.Model(inputs, outputs)


def test_grad_cam_mass_in_the_corner_the_model_sees():
    images = np.random.default_rng(1).random((2, 32, 32, 3), dtype=np.float32)
    heatmaps = grad_cam(corner_model(), images, "conv")
    for heatmap in heatmaps:
        assert heatmap[:16, :16].sum() / heatmap.sum() > 0.95
        assert heatmap[17:, :].max() == 0 and heatmap[:, 17:].max() == 0


def test_grad_cam_batches_matches_single_call():
    model = build_scratch_cnn(input_size=64)
    dataset = tf.data.Dataset.from_tensor_slices((IMAGES, np.zeros(3))).batch(2)
    np.testing.assert_allclose(grad_cam_batches(model, dataset, last_conv_layer(model)),
                               grad_cam(model, IMAGES, last_conv_layer(model)), atol=1e-5)


def test_upsample_heatmap():
    heatmap = np.zeros((4, 4), dtype=np.float32)
    heatmap[0, 0] = 1
    big = upsample_heatmap(heatmap, size=224)
    assert big.shape == (224, 224) and big.min() >= 0 and big.max() <= 1
    # Bilinear spreads a cell about half a cell into its neighbours, never further.
    assert big[:112, :112].sum() == pytest.approx(big.sum())
    assert big[112:, :].max() == 0 and big[:, 112:].max() == 0
    assert upsample_heatmap(np.stack([heatmap] * 3), size=32).shape == (3, 32, 32)


def test_pick_examples_mixes_melanoma_and_errors():
    labels = np.array(["mel"] * 10 + ["nv"] * 10)
    preds_a = labels.copy()
    preds_a[[0, 1, 10, 11]] = "bkl"  # some wrong answers in both groups
    picked = pick_examples(labels, preds_a, labels, n=6, seed=0)
    assert len(picked) == len(set(picked)) == 6
    assert {0, 1} & set(picked) and {10, 11} & set(picked)  # wrong melanoma and wrong other class
    assert sum(labels[picked] == "mel") == 2


def test_plot_grad_cam_examples_writes_png(tmp_path):
    images = np.random.default_rng(2).random((2, 32, 32, 3), dtype=np.float32)
    outputs = {"Model A": (np.random.default_rng(3).random((2, 4, 4)), np.eye(7)[[4, 5]])}
    path = plot_grad_cam_examples(images, ["mel", "nv"], outputs, tmp_path / "examples.png")
    assert path.exists() and path.stat().st_size > 0


def test_share_inside_mask_known_mass():
    from src.explain import share_inside_mask
    assert share_inside_mask([[1, 2], [3, 4]], [[1, 0], [1, 0]]) == 0.4
    assert np.isnan(share_inside_mask([[0]], [[1]]))


def test_mask_center_crop():
    from PIL import Image
    from src.lesion_overlap import align_mask
    image = np.zeros((4, 6), dtype=np.uint8)
    image[:, :3] = 255
    mask = align_mask(Image.fromarray(image))
    assert mask[:, :112].all() and not mask[:, 112:].any()


def test_occlusion_groups_use_matching_validation_predictions(tmp_path, monkeypatch):
    import io
    import json
    from zipfile import ZipFile
    import pandas as pd
    from PIL import Image
    from src import lesion_overlap as h3

    models = ("scratch_cnn", "imagenet_cnn", "biomedclip", "monet")
    ids = ["a", "b", "c"]
    split = pd.DataFrame({"image_id": ids, "split": "val"})
    monkeypatch.setattr(h3, "load_split", lambda: split)
    monkeypatch.setattr(h3, "REPO_ROOT", tmp_path)
    manifest = split[["image_id"]].assign(label=h3.CLASSES[0])
    manifest.to_csv(tmp_path / "val_image_ids.csv", index=False)
    pred_dir = tmp_path / "results/predictions"
    pred_dir.mkdir(parents=True)
    mask = Image.fromarray(np.full((4, 6), 255, dtype=np.uint8))
    png = io.BytesIO()
    mask.save(png, format="PNG")
    with ZipFile(tmp_path / "masks.zip", "w") as archive:
        for i in ids:
            archive.writestr(f"HAM10000_segmentations_lesion_tschandl/{i}_segmentation.png", png.getvalue())
    for model in models:
        probs = np.zeros((3, len(h3.CLASSES)))
        probs[:, :2] = [[.99, .01], [.49, .51], [.55, .45]]
        pred = manifest.join(pd.DataFrame(probs, columns=[f"p_{c}" for c in h3.CLASSES]))
        pred.iloc[::-1].to_csv(pred_dir / f"{model}_seed0_val.csv", index=False)
        if model in models[:2]:
            np.save(tmp_path / f"{model}_seed0_val_gradcam.npy", np.ones((3, 2, 2)))
        folder = tmp_path / "maps" / model
        folder.mkdir(parents=True)
        for i in ("a", "b"):
            np.save(folder / f"{i}.npy", np.full((224, 224), float(i == "a")))
    (tmp_path / "status.json").write_text(json.dumps({"completed": {m: ["b", "a"] for m in models}}))
    h3.analyze(tmp_path / "masks.zip", tmp_path, tmp_path, tmp_path, pred_dir)
    table = pd.read_csv(tmp_path / "heatmap_in_lesion.csv").query('method == "Occlusion"')
    assert len(table) == 12 and (table.n == 1).all()
    assert (table.query('group == "correct + confident"').mean_share == 1).all()
    assert (table.query('group != "correct + confident"').defined == 0).all()
    # The figure goes to the (patched) repo root, never to the real figures/ folder.
    assert (tmp_path / "figures" / "heatmap_in_lesion.png").exists()


def test_h3_figure_plots_the_committed_csv(tmp_path):
    import pandas as pd
    from src.data import REPO_ROOT
    from src.lesion_overlap import plot_overlap

    csv = REPO_ROOT / "results" / "heatmap_in_lesion.csv"
    values = plot_overlap(csv, tmp_path / "h3.png")
    table = pd.read_csv(csv).query("method == 'Grad-CAM'")
    assert values.shape == (2, 3) and (tmp_path / "h3.png").exists()
    for row in table.itertuples():
        assert values.loc[row.model, row.group] == row.mean_share * 100
    assert values.round(1).loc["scratch_cnn"].tolist() == [70.8, 58.3, 54.2]
    assert values.round(1).loc["imagenet_cnn"].tolist() == [40.1, 50.6, 46.9]


def test_occlusion_map_shape_and_range():
    from src.explain import occlusion_map

    def predict(images):
        scores = images[:, :16, :16].mean(axis=(1, 2, 3))
        return np.stack([scores, 1 - scores], axis=1)

    image = np.ones((32, 32, 3), dtype=np.float32)
    heatmap = occlusion_map(predict, image, patch=8, stride=4)

    assert heatmap.shape == (32, 32)
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0 and heatmap.max() <= 1
    assert heatmap[:16, :16].mean() > heatmap[16:, 16:].mean()


def test_occlusion_map_detects_important_region():
    from src.explain import occlusion_map

    def predict(images):
        score = images[:, :16, :16].mean(axis=(1, 2, 3))
        return np.stack([score, 1 - score], axis=1)

    image = np.ones((32, 32, 3), dtype=np.float32)
    heatmap = occlusion_map(predict, image, patch=16, stride=8)

    assert heatmap[:16, :16].mean() > 0
    assert heatmap[:16, :16].mean() > heatmap[16:, 16:].mean()


def test_nearest_neighbors_cosine_order():
    from src.explain import nearest_neighbors

    embeddings = np.array([
        [1, 0],
        [0.8, 0.2],
        [0, 1],
        [-1, 0],
    ], dtype=np.float32)

    indices, similarities = nearest_neighbors(embeddings, np.array([1, 0]), k=2)

    np.testing.assert_array_equal(indices, [0, 1])
    assert similarities[0] == pytest.approx(1.0)
    assert similarities[1] > 0.9
    assert np.all(similarities <= 1) and np.all(similarities >= -1)
