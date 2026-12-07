"""Measure validation heatmap mass within the annotated lesion (#38)."""

import argparse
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


def analyze(mask_zip, gradcam_dir, output):
    val = load_split().query("split == 'val'").image_id
    manifest = pd.read_csv(gradcam_dir / "val_image_ids.csv").set_index("image_id", verify_integrity=True)
    if set(manifest.index) != set(val):
        raise ValueError("Heatmap manifest differs from validation split")
    rows = []
    with ZipFile(mask_zip) as archive:
        for model in ("scratch_cnn", "imagenet_cnn"):
            pred = pd.read_csv(REPO_ROOT / f"results/predictions/{model}_seed0_val.csv")
            pred = pred.set_index("image_id", verify_integrity=True).loc[manifest.index]
            if not pred.label.equals(manifest.label):
                raise ValueError("Labels differ between manifest and predictions")
            probs = pred[[f"p_{c}" for c in CLASSES]].to_numpy()
            confidence = probs.max(axis=1)
            correct = np.array(CLASSES)[probs.argmax(axis=1)] == pred.label.to_numpy()
            maps = np.load(gradcam_dir / f"{model}_seed0_val_gradcam.npy", allow_pickle=False)
            if maps.ndim != 3 or len(maps) != len(manifest) or not np.isfinite(maps).all() or maps.min()<0 or maps.max()>1:
                raise ValueError("Invalid Grad-CAM stack")
            shares, areas = [], []
            for image_id, heat in zip(manifest.index, maps):
                with archive.open(f"HAM10000_segmentations_lesion_tschandl/{image_id}_segmentation.png") as f:
                    with Image.open(f) as image:
                        mask = align_mask(image)
                shares.append(share_inside_mask(upsample_heatmap(heat), mask))
                areas.append(mask.mean())
            for group, selected in [("correct + confident", correct & (confidence >= np.quantile(confidence, .8))),
                                    ("wrong", ~correct), ("unsure", confidence <= np.quantile(confidence, .2))]:
                values = np.asarray(shares)[selected]
                rows.append(dict(model=model, method="Grad-CAM", group=group, n=len(values),
                                 defined=np.isfinite(values).sum(), mean_share=np.nanmean(values),
                                 mean_mask_area=np.mean(np.asarray(areas)[selected])))
    table = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "heatmap_in_lesion.csv", index=False)
    ax = table.pivot(index="model", columns="group", values="mean_share").plot.bar(rot=0, ylim=(0, 1))
    ax.set(xlabel="", ylabel="Mean fraction of Grad-CAM mass inside lesion")
    (output / "figures").mkdir(exist_ok=True)
    ax.figure.tight_layout()
    ax.figure.savefig(output / "figures/heatmap_in_lesion.png")
    plt.close(ax.figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask_zip", type=Path)
    parser.add_argument("gradcam_dir", type=Path)
    args = parser.parse_args()
    analyze(args.mask_zip, args.gradcam_dir, REPO_ROOT / "results")
