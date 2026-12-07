"""Frozen T4.1 inference and validation checkpoint checks (issue #21)."""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score

from src.data import CLASSES, REPO_ROOT, load_split
from src.evaluate import MODELS, PROB_COLUMNS, evaluate_stacks
from src.training import save_predictions
from src.images import load_image

VALIDATION_ATOL = 1e-3


def inputs(model, split, ids, embeddings, image_dir):
    """Match saved embedding rows by ID, or use the CNNs' original image pipeline."""
    if model in ("scratch_cnn", "imagenet_cnn"):
        paths = [str(Path(image_dir) / f"{i}.jpg") for i in ids]
        return (tf.data.Dataset.from_tensor_slices(paths)
                .map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(32)
                .map(lambda x: tf.cast(x, tf.float32) / 255))
    prefix = Path(embeddings) / f"{model}_{split}"
    rows = pd.Index(pd.read_csv(f"{prefix}_image_ids.csv").image_id)
    matrix = np.load(f"{prefix}_embeddings.npy", allow_pickle=False)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError(f"{prefix}: invalid embedding matrix")
    if not rows.is_unique or set(rows) != set(ids) or len(matrix) != len(rows):
        raise ValueError(f"{prefix}: inconsistent embedding IDs")
    return matrix[rows.get_indexer(ids)]


def check_validation(model_paths, embeddings, image_dir, models=MODELS):
    """Report each checkpoint's agreement with the committed validation run."""
    ids = load_split().query("split == 'val'").image_id
    report = []
    for model in models:
        x = inputs(model, "val", ids, embeddings, image_dir)
        for seed in range(3):
            name = f"{model}_seed{seed}"
            ref = pd.read_csv(REPO_ROOT / f"results/predictions/{name}_val.csv").set_index("image_id")
            if not ref.index.is_unique or set(ref.index) != set(ids):
                raise ValueError(f"Unexpected validation IDs for {name}")
            expected = ref.loc[ids, PROB_COLUMNS].to_numpy()
            net = tf.keras.models.load_model(model_paths[model] / f"{name}.keras", compile=False)
            probs = net.predict(x, verbose=0)
            changed = int((probs.argmax(1) != expected.argmax(1)).sum())
            report.append(dict(model=model, seed=seed, changed=changed,
                               max_abs_difference=np.abs(probs - expected).max(),
                               passed=changed == 0 and np.allclose(probs, expected, atol=VALIDATION_ATOL, rtol=0)))
    return pd.DataFrame(report)


def run_final(model_paths, embeddings, image_dir, reference, output, validation):
    """Run the accepted checkpoints and archive predictions before computing metrics."""
    required = {(model, seed) for model in MODELS for seed in range(3)}
    if (len(validation) != len(required) or set(zip(validation.model, validation.seed)) != required
            or not validation.passed.eq(True).all()):
        raise ValueError("All 12 validation checkpoint checks must pass")
    ids = reference.image_id
    labels = reference.label.to_numpy()
    if (len(ids) != 1512 or not ids.is_unique or set(ids) & set(load_split().image_id)
            or set(labels) != set(CLASSES)):
        raise ValueError("Unexpected official test IDs, labels, or class coverage")
    for model in MODELS:
        for seed in range(3):
            path = model_paths[model] / f"{model}_seed{seed}.keras"
            if not path.is_file():
                raise FileNotFoundError(path)
    for image_id in ids:
        path = Path(image_dir) / f"{image_id}.jpg"
        if not path.is_file():
            raise FileNotFoundError(path)
    features = {model: inputs(model, "test", ids, embeddings, image_dir)
                for model in ("biomedclip", "monet")}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    validation.to_csv(output / "checkpoint_checks.csv", index=False)
    stacks, metrics = {}, []
    for model in MODELS:
        x = features[model] if model in features else inputs(model, "test", ids, embeddings, image_dir)
        for seed in range(3):
            net = tf.keras.models.load_model(model_paths[model] / f"{model}_seed{seed}.keras", compile=False)
            probs = net.predict(x, verbose=0)
            save_predictions(model, seed, "test", ids, labels, probs, output / "predictions")
            predicted = np.array(CLASSES)[probs.argmax(axis=1)]
            metrics.append(dict(model=model, seed=seed, balanced_accuracy=balanced_accuracy_score(labels, predicted),
                                melanoma_sensitivity=np.mean(predicted[labels == "mel"] == "mel")))
        # Match the CSV-based precision used in the validation analysis.
        stacks[model] = np.stack([pd.read_csv(output / "predictions" / f"{model}_seed{s}_test.csv")
                                  [PROB_COLUMNS].to_numpy() for s in range(3)])
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(output / "per_seed.csv", index=False)
    table = metrics.groupby("model")[["balanced_accuracy", "melanoma_sensitivity"]].agg(["mean", "std"])
    table.columns = ["_".join(pair) for pair in table.columns]
    auc, _ = evaluate_stacks(stacks, labels, include_curves=False)
    auc.to_csv(output / "error_detection.csv", index=False, na_rep="undefined")
    table = table.join(auc.query("group == 'overall'").pivot(index="model", columns="measure", values="auroc"))
    table.to_csv(output / "summary.csv")
    return table
