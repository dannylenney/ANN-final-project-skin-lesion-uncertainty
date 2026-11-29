
from pathlib import Path
import os

import numpy as np
import pandas as pd


def extract_and_save_embeddings(
    encoder_name,
    split_name,
    image_ids,
    image_dir,
    output_dir,
    preprocessor,
    model,
    device,
    extract_fn,
    batch_size=32,
    force=False,
):
    """Extract, validate, and save image embeddings for one encoder and split."""

    image_ids = [str(image_id) for image_id in image_ids]
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_ids:
        raise ValueError("image_ids cannot be empty.")

    if len(image_ids) != len(set(image_ids)):
        raise ValueError("image_ids contains duplicates.")

    embeddings_path = output_dir / f"{encoder_name}_{split_name}_embeddings.npy"
    ids_path = output_dir / f"{encoder_name}_{split_name}_image_ids.csv"

    # Check whether previous outputs exist.
    embeddings_exists = embeddings_path.exists()
    ids_exists = ids_path.exists()

    if (embeddings_exists or ids_exists) and not force:
        if not (embeddings_exists and ids_exists):
            raise ValueError(
                "Incomplete existing output pair. Use force=True to replace it."
            )

        try:
            existing_embeddings = np.load(embeddings_path, allow_pickle=False)
            existing_ids = pd.read_csv(ids_path)["image_id"].astype(str).tolist()

            valid = (
                existing_embeddings.ndim == 2
                and existing_embeddings.shape[0] == len(image_ids)
                and np.isfinite(existing_embeddings).all()
                and existing_ids == image_ids
            )
        except Exception as exc:
            raise ValueError(
                "Existing outputs could not be validated. Use force=True to replace them."
            ) from exc

        if not valid:
            raise ValueError(
                "Existing outputs failed validation. Use force=True to replace them."
            )

        print(f"Skipping {encoder_name}/{split_name}: valid outputs already exist.")
        return existing_embeddings

    # Resolve image paths and check that every image exists.
    image_paths = [image_dir / f"{image_id}.jpg" for image_id in image_ids]

    missing = [str(path) for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images are missing. First missing file: {missing[0]}"
        )

    # Extract embeddings.
    embeddings = extract_fn(
        image_paths,
        preprocessor,
        model,
        device,
        batch_size=batch_size,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Validate newly extracted embeddings.
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {embeddings.shape}.")

    if embeddings.shape[0] != len(image_ids):
        raise ValueError(
            f"Expected {len(image_ids)} embedding rows, got {embeddings.shape[0]}."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain non-finite values.")

    # Write temporary files, then replace the final files.
    temp_embeddings = embeddings_path.with_name(embeddings_path.name + ".tmp")
    temp_ids = ids_path.with_name(ids_path.name + ".tmp")

    try:
        with open(temp_embeddings, "wb") as file:
            np.save(file, embeddings)

        pd.DataFrame({"image_id": image_ids}).to_csv(temp_ids, index=False)

        os.replace(temp_embeddings, embeddings_path)
        os.replace(temp_ids, ids_path)

    finally:
        if temp_embeddings.exists():
            temp_embeddings.unlink()
        if temp_ids.exists():
            temp_ids.unlink()

    print(f"Saved {encoder_name}/{split_name}:")
    print(f"  Embeddings: {embeddings.shape}")
    print(f"  IDs: {len(image_ids)}")
    print(f"  Files: {output_dir}")

    return embeddings
