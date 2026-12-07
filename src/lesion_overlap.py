"""Measure validation heatmap mass within the annotated lesion (#38)."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data import CLASSES, REPO_ROOT, load_split
from src.explain import share_inside_mask, upsample_heatmap


def align_mask(image):
    """Center crop with the same integer offsets as src.images.load_image."""
    width, height = image.size
    side = min(width, height)
    x, y = (width - side) // 2, (height - side) // 2
    crop = image.convert("L").crop((x, y, x + side, y + side))
    return np.asarray(crop.resize((224, 224), Image.Resampling.NEAREST)) > 0


def prediction_groups(path, manifest):
    pred = pd.read_csv(path).set_index("image_id")
    if not pred.index.is_unique or set(pred.index) != set(manifest.index):
        raise ValueError(f"{path}: expected one prediction per validation image")
    pred = pred.loc[manifest.index]
    if not pred.label.equals(manifest.label):
        raise ValueError(f"{path}: labels differ from heatmap manifest")
    probs = pred[[f"p_{c}" for c in CLASSES]].to_numpy()
    if not (np.isfinite(probs).all() and (probs >= 0).all() and np.allclose(probs.sum(1), 1)):
        raise ValueError(f"{path}: invalid probabilities")
    confidence = pd.Series(probs.max(axis=1), index=pred.index)
    correct = np.array(CLASSES)[probs.argmax(axis=1)] == pred.label
    return {"correct + confident": correct & (confidence >= confidence.quantile(.8)),
            "wrong": ~correct, "unsure": confidence <= confidence.quantile(.2)}


def summarize(archive, model, method, samples, groups):
    observations = []
    for image_id, heat in samples:
        if heat.ndim != 2 or not np.isfinite(heat).all() or heat.min() < 0 or heat.max() > 1:
            raise ValueError(f"{model}/{image_id}: invalid heatmap")
        with archive.open(f"HAM10000_segmentations_lesion_tschandl/{image_id}_segmentation.png") as f:
            with Image.open(f) as image:
                mask = align_mask(image)
        aligned = upsample_heatmap(heat) if method == "Grad-CAM" else heat
        observations.append((image_id, share_inside_mask(aligned, mask), mask.mean()))
    data = pd.DataFrame(observations, columns=["image_id", "share", "area"]).set_index("image_id")
    for group, selector in groups.items():
        subset = data.loc[selector.loc[data.index]]
        yield dict(model=model, method=method, group=group, n=len(subset), defined=subset.share.count(),
                   mean_share=subset.share.mean(), mean_mask_area=subset.area.mean())


GROUPS = ["correct + confident", "wrong", "unsure"]
MODEL_NAMES = {"scratch_cnn": "Scratch CNN", "imagenet_cnn": "EfficientNet"}


def plot_overlap(csv_path, path):
    """Bar chart of the Grad-CAM rows of heatmap_in_lesion.csv; return the plotted percentages.

    One group of bars per CNN, one bar per prediction group, height = mean_share x 100.
    Occlusion rows are left out. Returns a DataFrame (models x groups) of the bar heights.
    """
    table = pd.read_csv(csv_path).query("method == 'Grad-CAM'")
    values = (table.pivot(index="model", columns="group", values="mean_share") * 100)
    values = values.reindex(index=list(MODEL_NAMES), columns=GROUPS)
    if values.isna().any().any():
        raise ValueError(f"{csv_path}: missing Grad-CAM rows for some model or group")
    ax = values.rename(index=MODEL_NAMES).plot.bar(rot=0, ylim=(0, 100), figsize=(7, 4.5))
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.set(xlabel="", ylabel="Grad-CAM heat inside the lesion (%)",
           title="Share of Grad-CAM heat inside the lesion mask (seed 0, validation)")
    ax.legend(title="Prediction group")
    ax.figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(path, dpi=120)
    plt.close(ax.figure)
    return values


def analyze(mask_zip, gradcam_dir, output, occlusion_run=None, occlusion_predictions=None,
            figure_dir=None):
    """Write heatmap_in_lesion.csv to output and the figure to figure_dir (default: figures/)."""
    figure_dir = REPO_ROOT / "figures" if figure_dir is None else figure_dir  # read at call time
    val = load_split().query("split == 'val'").image_id
    manifest = pd.read_csv(gradcam_dir / "val_image_ids.csv").set_index("image_id")
    if not manifest.index.is_unique or set(manifest.index) != set(val):
        raise ValueError("Heatmap manifest differs from validation split")
    rows = []
    with ZipFile(mask_zip) as archive:
        for model in ("scratch_cnn", "imagenet_cnn"):
            groups = prediction_groups(REPO_ROOT / f"results/predictions/{model}_seed0_val.csv", manifest)
            maps = np.load(gradcam_dir / f"{model}_seed0_val_gradcam.npy", allow_pickle=False)
            if maps.ndim != 3 or len(maps) != len(manifest):
                raise ValueError("Invalid Grad-CAM stack")
            rows.extend(summarize(archive, model, "Grad-CAM", zip(manifest.index, maps), groups))
        if occlusion_run is not None:
            completed = json.loads((occlusion_run / "status.json").read_text())["completed"]
            for model in ("scratch_cnn", "imagenet_cnn", "biomedclip", "monet"):
                ids = pd.Index(completed[model])
                if ids.empty or not ids.is_unique or not ids.isin(val).all():
                    raise ValueError(f"{model}: expected unique validation IDs")
                groups = prediction_groups(occlusion_predictions / f"{model}_seed0_val.csv", manifest)
                folder = occlusion_run / "maps" / model
                samples = ((i, np.load(folder / f"{i}.npy", allow_pickle=False)) for i in ids)
                rows.extend(summarize(archive, model, "Occlusion", samples, groups))
    table = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "heatmap_in_lesion.csv", index=False)
    plot_overlap(output / "heatmap_in_lesion.csv", figure_dir / "heatmap_in_lesion.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask_zip", type=Path, nargs="?")
    parser.add_argument("gradcam_dir", type=Path, nargs="?")
    parser.add_argument("--plot-only", action="store_true",
                        help="Only redraw figures/heatmap_in_lesion.png from results/heatmap_in_lesion.csv")
    parser.add_argument("--occlusion-run", type=Path, help="Run with maps on the centered 224-pixel crop")
    parser.add_argument("--occlusion-predictions", type=Path, help="Validation CSVs from the generating checkpoints")
    args = parser.parse_args()
    if args.plot_only:
        plot_overlap(REPO_ROOT / "results/heatmap_in_lesion.csv", REPO_ROOT / "figures/heatmap_in_lesion.png")
        raise SystemExit
    if args.mask_zip is None or args.gradcam_dir is None:
        parser.error("mask_zip and gradcam_dir are required unless --plot-only")
    if bool(args.occlusion_run) != bool(args.occlusion_predictions):
        parser.error("Supply both occlusion inputs together")
    analyze(args.mask_zip, args.gradcam_dir, REPO_ROOT / "results",
            args.occlusion_run, args.occlusion_predictions)
