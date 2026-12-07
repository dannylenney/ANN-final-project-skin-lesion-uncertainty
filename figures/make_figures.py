"""Remake the figures that need only committed result files (no images, models or GPU).

Run from the repository root:  python figures/make_figures.py

It calls the existing plotting code in src/evaluate.py, which rebuilds
auroc_per_class.png and referral_curves.png from results/predictions/*_val.csv
(and heatmap_in_lesion.png from results/heatmap_in_lesion.csv)
(and rewrites results/auroc_per_class.csv and results/referral_curves.csv with the
same values). The other figures need the images or the trained models; see
figures/README.md for the notebook that makes each one.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import FIGURES_DIR, MODELS, REPO_ROOT, evaluate, save_results  # noqa: E402
from src.lesion_overlap import plot_overlap  # noqa: E402


def main():
    results = REPO_ROOT / "results"
    table, curves = evaluate(results / "predictions", MODELS)
    save_results(table, curves, results, figure_dir=FIGURES_DIR)
    plot_overlap(results / "heatmap_in_lesion.csv", FIGURES_DIR / "heatmap_in_lesion.png")
    for name in ("auroc_per_class.png", "referral_curves.png", "heatmap_in_lesion.png"):
        print("Saved", FIGURES_DIR / name)


if __name__ == "__main__":
    main()
