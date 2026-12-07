# Figures

All figures for the blog post and the README. Each row says what the figure shows and which code makes it. Cell numbers count code cells only, from the top of the notebook.

## Made from committed files

These three need only committed files in `results/`. No images, models or GPU. From the repository root:

```bash
python figures/make_figures.py
```

It calls `evaluate()` and `save_results()` in `src/evaluate.py`, and `plot_overlap()` in `src/lesion_overlap.py`. It also rewrites `results/auroc_per_class.csv` and `results/referral_curves.csv` with the same values.

| Figure | What it shows | Code |
|---|---|---|
| `auroc_per_class.png` | For each model and true class, how well each of the six doubt scores ranks the model's mistakes above its correct answers (validation set). | `figures/make_figures.py`, or `python -m src.evaluate` |
| `referral_curves.png` | For each model, the balanced accuracy left after the most doubtful 0 to 50% of validation images are set aside, for each doubt score and for random referral. | `figures/make_figures.py`, or `python -m src.evaluate` |
| `heatmap_in_lesion.png` | For the scratch CNN and EfficientNet (seed 0, validation), the average share of Grad-CAM heat that falls inside the lesion mask, for correct and confident, wrong, and unsure predictions (H3). | `figures/make_figures.py`, or `python -m src.lesion_overlap --plot-only`. Both draw it from `results/heatmap_in_lesion.csv`. Remaking the CSV itself needs the lesion masks and the Grad-CAM maps: `python -m src.lesion_overlap MASK_ZIP GRADCAM_DIR` (see `results/lesion_overlap.md`). |

## Made from the data or the trained models

These need the HAM10000 files or the trained models, so they are made in a notebook.

| Figure | What it shows | Code | Needs |
|---|---|---|---|
| `eda_class_counts.png` | The number of training images per diagnosis. | `notebooks/00_eda.ipynb`, code cell 2 (run cells 1 and 2) | The ISIC 2018 label and lesion CSVs in `data/raw/` (the cell also prints the test-set label counts next to the table; no test images are used). Runs on a laptop CPU. |
| `eda_training_grid.png` | Eight random training images for each diagnosis. | `notebooks/00_eda.ipynb`, code cell 5 (run cells 1 to 5) | The training images in `data/raw/`. Runs on a laptop CPU. |
| `scratch_cnn_seed{0,1,2}_training_curve.png` | Training and validation loss and accuracy per epoch for each seed of the scratch CNN. | `notebooks/02_train_scratch_cnn.ipynb`, code cell 3 | A Colab GPU. The cell trains the models and saves the curves to the run folder on Drive (`results/runs/scratch_cnn_<time>_<commit>/figures/`); we copied them here by hand. The numbers behind each curve are committed in `results/histories/scratch_cnn_seed{k}_history.csv`. |
| `imagenet_cnn_seed{0,1,2}_training_curve.png` | The same for the fine-tuned EfficientNetB0. The dashed line marks the start of stage 2, when the top of the base is unfrozen. | `notebooks/03_train_efficientnet.ipynb`, code cell 3 | A Colab GPU. As above, saved to `results/runs/imagenet_cnn_<time>_<commit>/figures/` and copied here. The numbers are in `results/histories/imagenet_cnn_seed{k}_history.csv`. |
| `grad_cam_examples.png` | Six validation images with the Grad-CAM heatmap of both seed-0 CNNs: which parts of the image pushed each model towards its answer. | `notebooks/04_grad_cam.ipynb`, code cell 3 (calls `plot_grad_cam_examples` in `src/explain.py`) | A Colab GPU, the images, and the two seed-0 CNN models on Drive. Saved to `results/runs/grad_cam_<time>_<commit>/figures/` and copied here. |
| `unsure_gallery.png` | The 3 most doubtful validation images of each class (one photo per lesion), with the true label, the averaged prediction and the doubt (1 minus the top probability of the prediction averaged over 4 models x 3 seeds). | `notebooks/08_unsure_gallery.ipynb`, code cell 4 (calls `plot_unsure_gallery` in `src/gallery.py`). The picks come from `python -m src.gallery`, which writes `results/unsure_gallery_selection.csv` from the committed predictions. | A Colab GPU and the images. Saved to `results/runs/unsure_gallery_<time>_<commit>/figures/` on Drive and copied here. |
| `unsure_gallery_grad_cam.png` | For the most doubtful image of each class, the Grad-CAM heatmap of both seed-0 CNNs for the class each CNN predicted. | `notebooks/08_unsure_gallery.ipynb`, code cell 5 (`grad_cam`, `upsample_heatmap` and `plot_heatmap_rows`) | A Colab GPU, the images, and the two seed-0 CNN models on Drive. Run cells 1 to 5; cell 3 stops if a model doesn't reproduce its committed predictions. |
| `unsure_gallery_occlusion.png` | For the same 7 images, how much each seed-0 model's top-class probability drops when a 32x32 grey patch hides each part of the image. BiomedCLIP and MONET see the center-cropped image here; on the 21 gallery images their prediction matches the committed seed-0 prediction for 95% (BiomedCLIP) and 76% (MONET). | `notebooks/08_unsure_gallery.ipynb`, code cell 6 (`occlusion_map` and `make_predictors`) | A Colab GPU, the images, all four seed-0 models and both encoders. Maps are reused from or saved to `results/occlusion_20261206/maps/` on Drive. |

The training curves are saved by code inside notebooks 02 and 03, not by a function in `src/`. Rerunning those cells retrains the models.
