
import numpy as np
import pandas as pd
import pytest

from src.embedding_pipeline import extract_and_save_embeddings


def make_test_images(image_dir, image_ids):
    image_dir.mkdir(parents=True, exist_ok=True)
    for image_id in image_ids:
        (image_dir / f"{image_id}.jpg").write_bytes(b"test image")


def fake_extract(image_paths, preprocessor, model, device, batch_size=32):
    return np.ones((len(image_paths), 5), dtype=np.float32)


def test_saves_embeddings_and_ids(tmp_path):
    image_dir = tmp_path / "images"
    output_dir = tmp_path / "outputs"
    image_ids = ["image_1", "image_2"]
    make_test_images(image_dir, image_ids)

    result = extract_and_save_embeddings(
        "fake", "train", image_ids, image_dir, output_dir,
        None, None, "cpu", fake_extract
    )

    saved = np.load(output_dir / "fake_train_embeddings.npy")
    saved_ids = pd.read_csv(
        output_dir / "fake_train_image_ids.csv"
    )["image_id"].tolist()

    assert result.shape == (2, 5)
    assert np.array_equal(saved, result)
    assert saved_ids == image_ids


def test_skips_valid_existing_outputs(tmp_path):
    image_dir = tmp_path / "images"
    output_dir = tmp_path / "outputs"
    image_ids = ["image_1", "image_2"]
    make_test_images(image_dir, image_ids)

    extract_and_save_embeddings(
        "fake", "train", image_ids, image_dir, output_dir,
        None, None, "cpu", fake_extract
    )

    def should_not_run(*args, **kwargs):
        raise AssertionError("Extraction should have been skipped")

    result = extract_and_save_embeddings(
        "fake", "train", image_ids, image_dir, output_dir,
        None, None, "cpu", should_not_run
    )

    assert result.shape == (2, 5)


def test_rejects_incomplete_output_pair(tmp_path):
    image_dir = tmp_path / "images"
    output_dir = tmp_path / "outputs"
    image_ids = ["image_1"]
    make_test_images(image_dir, image_ids)

    output_dir.mkdir()
    np.save(output_dir / "fake_train_embeddings.npy",
            np.ones((1, 5), dtype=np.float32))

    with pytest.raises(ValueError, match="Incomplete existing output pair"):
        extract_and_save_embeddings(
            "fake", "train", image_ids, image_dir, output_dir,
            None, None, "cpu", fake_extract
        )


def test_force_replaces_incomplete_output_pair(tmp_path):
    image_dir = tmp_path / "images"
    output_dir = tmp_path / "outputs"
    image_ids = ["image_1"]
    make_test_images(image_dir, image_ids)

    output_dir.mkdir()
    np.save(output_dir / "fake_train_embeddings.npy",
            np.zeros((1, 5), dtype=np.float32))

    result = extract_and_save_embeddings(
        "fake", "train", image_ids, image_dir, output_dir,
        None, None, "cpu", fake_extract, force=True
    )

    saved = np.load(output_dir / "fake_train_embeddings.npy")
    assert np.array_equal(result, saved)
    assert np.all(saved == 1)


def test_rejects_missing_images(tmp_path):
    image_dir = tmp_path / "images"
    output_dir = tmp_path / "outputs"

    with pytest.raises(FileNotFoundError):
        extract_and_save_embeddings(
            "fake", "train", ["missing_image"], image_dir, output_dir,
            None, None, "cpu", fake_extract
        )
