"""Unsure-cases gallery (#20): pick the most doubtful validation images and plot them.

Doubt here is 1 minus the top probability of the averaged prediction of all 4 models x
3 seeds (softmax_doubt on the 12-run average). Run with python -m src.gallery to write
results/unsure_gallery_selection.csv from the committed validation predictions.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CLASSES, REPO_ROOT, load_metadata
from src.doubt import softmax_doubt
from src.evaluate import MODELS, load_stacks

SELECTION_CSV = REPO_ROOT / "results" / "unsure_gallery_selection.csv"


def select_unsure(stacks, labels, image_ids, lesion_ids, n=3):
    """The n most doubtful images per true class, most doubtful first, one per lesion.

    HAM10000 has several photos of some lesions; only the most doubtful photo of each
    lesion can be picked (lesion_ids: one per image, from load_metadata()).

    stacks: {model: (seeds, images, classes)} in CLASSES order. Returns one row per pick
    with image_id, label, rank (1 = most doubtful in its class), each model's
    seed-averaged prediction and top probability, the ensemble prediction and the doubt.
    """
    labels, image_ids, lesion_ids = np.asarray(labels), np.asarray(image_ids), np.asarray(lesion_ids)
    model_means = {model: stack.mean(axis=0) for model, stack in stacks.items()}
    ensemble = np.concatenate(list(stacks.values())).mean(axis=0)  # all models x seeds
    doubt = softmax_doubt(ensemble)

    table = pd.DataFrame({"image_id": image_ids, "lesion_id": lesion_ids, "label": labels})
    for model, probs in model_means.items():
        table[f"{model}_pred"] = np.asarray(CLASSES)[probs.argmax(axis=1)]
        table[f"{model}_top_prob"] = probs.max(axis=1)
    table["ensemble_pred"] = np.asarray(CLASSES)[ensemble.argmax(axis=1)]
    table["doubt"] = doubt

    picks = []
    for name in CLASSES:
        rows = np.flatnonzero(labels == name)
        ranked = table.iloc[rows[np.argsort(-doubt[rows], kind="stable")]]
        top = ranked.drop_duplicates("lesion_id").head(n)  # keeps each lesion's most doubtful photo
        picks.append(top.assign(rank=np.arange(1, len(top) + 1)))
    columns = ["image_id", "lesion_id", "label", "rank", *table.columns[3:]]
    return pd.concat(picks, ignore_index=True)[columns]


def plot_unsure_gallery(images, table, path, n_per_class=3):
    """Grid with one row per class: each image with its true label, ensemble prediction and doubt.

    images are 0-1 arrays in the same order as table (from select_unsure).
    """
    classes = list(dict.fromkeys(table["label"]))
    fig, axes = plt.subplots(len(classes), n_per_class, figsize=(8, 2.9 * len(classes)),
                             squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for (_, row), image in zip(table.iterrows(), images):
        ax = axes[classes.index(row["label"]), int(row["rank"]) - 1]
        ax.imshow(image)
        right = row["ensemble_pred"] == row["label"]
        ax.set_title(f"true {row['label']}, predicted {row['ensemble_pred']}\ndoubt {row['doubt']:.2f}",
                     fontsize=11, color="green" if right else "red")
    fig.suptitle("Most doubtful validation images per class\n"
                 "doubt = 1 minus the top probability of the averaged prediction (4 models x 3 seeds)\n"
                 "green = averaged prediction right, red = wrong", fontsize=10)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def plot_heatmap_rows(images, row_titles, maps_by_name, path, title=None):
    """One row per image: the image, then each heatmap overlaid on it.

    maps_by_name maps a column title to heatmaps at the image size (n, h, w), in 0-1.
    Sized for about 800 px width.
    """
    n_rows, n_cols = len(images), 1 + len(maps_by_name)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8, 8 / n_cols * n_rows + 0.8), squeeze=False,
                             layout="constrained")
    for row, (image, row_title) in enumerate(zip(images, row_titles)):
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(row_title, fontsize=9)
        for col, (name, heatmaps) in enumerate(maps_by_name.items(), start=1):
            axes[row, col].imshow(image)
            axes[row, col].imshow(heatmaps[row], cmap="jet", alpha=0.4, vmin=0, vmax=1)
            if row == 0:
                axes[row, col].set_title(name, fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


if __name__ == "__main__":
    stacks, labels, image_ids = load_stacks(REPO_ROOT / "results" / "predictions", MODELS)
    lesion_ids = load_metadata().set_index("image_id").loc[image_ids, "lesion_id"]
    select_unsure(stacks, labels, image_ids, lesion_ids).to_csv(SELECTION_CSV, index=False)
    print("Saved", SELECTION_CSV)
