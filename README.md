# Classifying Skin Lesions with Uncertainty

Final project for Artificial Neural Networks and Deep Learning B (DIS Copenhagen, Fall 2026).
Danny Lenney, Jachin Choi, Ofri Geva.

## Problem

Which models flag their own mistakes, especially for rare diagnoses, and what do image-based explanations show about the cases they find uncertain?

We train four classifiers on seven skin-lesion diagnoses, three seeds each: a CNN trained from scratch, a fine-tuned EfficientNetB0, and Keras heads on frozen BiomedCLIP and MONET image embeddings.

- **H1:** the fine-tuned EfficientNet beats the scratch CNN on balanced accuracy.
- **H2:** within each class, mutual information across seeds or across models flags mistakes better than softmax doubt.
- **H3:** for correct, confident predictions, more of the heatmap falls inside the lesion than for wrong or unsure ones.

The full plan is in [docs/plan.md](docs/plan.md).


## Follow one image through the code

| Step | What happens | Where to read |
|---|---|---|
| Choose the images | Join diagnosis labels to the committed split by image ID. Every photo of a lesion goes into the same split. | [Data loader](src/data.py) · [Split CSV](results/splits/train_val_split.csv) |
| Learn the classifier | The CNNs learn from pixels. BiomedCLIP and MONET turn images into vectors called embeddings. A small Keras classifier learns to turn each vector into seven diagnosis probabilities. | [CNNs](src/cnn_models.py) · [Embedding extraction](src/embedding_pipeline.py) · [Keras heads](src/heads.py) · [Training loop](src/training.py) |
| Save the prediction | Each seed writes one row per image with its ID, true label, and seven probabilities. These files connect the training notebooks to the evaluation code. | [Prediction CSVs](results/predictions/) |
| Check whether doubt helps | Compute doubt from the saved probabilities and measure whether it ranks mistakes above correct predictions. Referral curves show accuracy among the images left after setting aside the most doubtful ones. | [Doubt scores](src/doubt.py) · [Validation evaluation](src/evaluate.py) |
| Explain the prediction | Grad-CAM highlights regions that support the CNN's predicted class. The lesion mask lets us measure how much of that heat falls inside the lesion. | [Grad-CAM](src/explain.py) · [Example figure](figures/grad_cam_examples.png) |
| Report the final test | Check the saved models on validation before scoring the official test set, then save the predictions and metrics for review. | [Final evaluator](src/final_test.py) · [Test results](results/final_test/) |

For example, MONET seed 0 gave image `ISIC_0024313` a top probability of **0.665** for a nevus (`nv`). Its label is melanoma (`mel`), so the prediction is wrong and its softmax doubt is **1 − 0.665 ≈ 0.335**. Seeds 1 and 2 also picked nevus, so seed vote disagreement is zero. That shows how several runs can agree on a mistake. [MONET validation predictions](results/predictions/monet_seed0_val.csv)

The [notebooks](notebooks/) show which code runs in each experiment. The [tests](tests/) use small inputs to check the reusable functions. Raw data, embeddings, model checkpoints, and full heatmap arrays are stored outside Git. The repository has the prediction tables, run records, and [figures](figures/README.md).

## Data

We use [HAM10000](https://doi.org/10.7910/DVN/DBW86T) (10,015 dermatoscope images, 7 diagnoses) from the [ISIC 2018 Challenge, Task 3](https://challenge.isic-archive.com/data/#2018). The official ISIC 2018 Task 3 test set (1,512 images) was used once, for the final evaluation.

From the repository root, run `python -m src.download_data --unzip` to download and extract the ISIC images and labels. The downloader uses `DATA_DIR` or defaults to `data/raw/`. [Download script](src/download_data.py)

Download the HAM10000 lesion segmentation masks separately from Harvard Dataverse, accept the dataset terms, and store them alongside the raw data. These masks are used to measure how much of each heatmap falls inside the lesion. [Mask download (doi:10.7910/DVN/DBW86T)](https://doi.org/10.7910/DVN/DBW86T) · [Storage and verification instructions in #36](https://github.com/dannylenney/ANN-final-project-skin-lesion-uncertainty/issues/36)

License: CC-BY-NC. Citation: Tschandl, P., Rosendahl, C., & Kittler, H. (2018). Scientific Data. doi:10.1038/sdata.2018.161

### Data split

Everyone trains on the same split: `results/splits/train_val_split.csv` (columns `image_id`, `split` = `train` or `val`).
It covers the 10,015 training images (8,011 train, 2,004 val). The official test set is not in it.

How it was made (`src/data.py`): `StratifiedGroupKFold` with 5 folds, grouped by `lesion_id` and stratified by label, seed 0; the first fold is validation.
No lesion is in both splits, all 7 classes are in validation, and class shares in train and val differ by at most 0.05 percentage points.

**Always use `load_split()`** to get the split. Don't call `make_split()` again: its result depends on the library versions, even with the same seed (in Colab with scikit-learn 1.6.1 and pandas 2.2.3, 3,236 images land in a different split). The committed file is the single source of truth.

```python
from src.data import load_metadata, load_split
df = load_metadata().merge(load_split(), on="image_id")  # adds a "split" column
```

The file was made with the snippet below. It only reproduces the same file with scikit-learn 1.9.1 and pandas 3.0.5:

```python
from src.data import load_metadata, make_split
make_split(load_metadata(), val_frac=0.2, seed=0).sort_values("image_id").to_csv("results/splits/train_val_split.csv", index=False)
```

## Setup

**Local (laptop, CPU).** Python 3.11:

```bash
conda create -n ann python=3.11
conda activate ann
pip install -r requirements.txt
pytest
```

`requirements.txt` covers everything except the two image encoders. For the encoders, also install `requirements-biomedclip.txt` (BiomedCLIP, open_clip) or `requirements-monet.txt` (MONET, transformers). PyTorch is only used to turn images into embeddings. The MONET and BiomedCLIP text helpers are unused by the current experiments. See [the encoder smoke test](docs/SMOKE_TEST.md) for a one-image check of the BiomedCLIP encoder.

`src/data.py` finds the data folder from its `data_dir` argument, then the `DATA_DIR` environment variable, then `data/raw`.

**Colab (GPU).** Our Colab notebooks mount Google Drive, copy the zip files to the Colab disk (much faster to read than Drive), and check out a pinned commit of this repository. The data part looks like this:

```python
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/data/raw
!cp /content/drive/MyDrive/ANN-project/data/raw/*.zip /content/drive/MyDrive/ANN-project/data/raw/*.csv /content/data/raw/
!cd /content/data/raw && for f in *.zip; do unzip -q -o "$f"; done
import os
os.environ["DATA_DIR"] = "/content/data/raw"
```

Embeddings, trained models and heatmaps stay in the shared Drive folder `MyDrive/ANN-project/`, never in git.

## How to run

Start with the notebooks for the model or result you need. The CNN notebooks use the images directly. Run embedding extraction before training the BiomedCLIP and MONET heads. Once predictions are saved, the validation analysis can run without training again. The official test run is complete. Its archived predictions and tables are available for review.

| Notebook | What it does | Runs on | Writes |
|---|---|---|---|
| [00_eda](notebooks/00_eda.ipynb) | Class counts and example images. | Laptop CPU | `figures/eda_*.png` |
| [01_extract_embeddings](notebooks/01_extract_embeddings.ipynb) | Turns every image into a BiomedCLIP and a MONET embedding. | Colab GPU | `.npy` embeddings on Drive |
| [02_train_scratch_cnn](notebooks/02_train_scratch_cnn.ipynb) | Trains the scratch CNN, 3 seeds. | Colab GPU | Predictions, models, histories and training curves in a Drive run folder |
| [03_train_efficientnet](notebooks/03_train_efficientnet.ipynb) | Fine-tunes EfficientNetB0 in two stages, 3 seeds. | Colab GPU | The same, in its own Drive run folder |
| [04_grad_cam](notebooks/04_grad_cam.ipynb) | Grad-CAM heatmaps for both seed-0 CNNs on all validation images. | Colab GPU | Heatmaps on Drive, `grad_cam_examples.png` |
| [05_train_heads](notebooks/05_train_heads.ipynb) | Trains the Keras heads on the BiomedCLIP and MONET embeddings, 3 seeds each. | Colab | Predictions and models in a Drive run folder |
| 06_occlusion_maps | Occlusion maps for all four models and nearest training images, on 150 validation images. Arrives with PR #48. | Colab | Maps and neighbor tables on Drive |
| [07_final_test](notebooks/07_final_test.ipynb) | Checks every model against its validation predictions, then scores the official test set once. | Laptop CPU | `results/final_test/` |

The prediction files and training histories that the results use are committed in `results/predictions/` and `results/histories/`. To remake the H2 tables and figures from them, run `python -m src.evaluate`. [figures/README.md](figures/README.md) lists the code behind every figure.

## Results

Validation numbers come from the 2,004 validation images. Test numbers come from the 1,512 official test images, scored once after all choices were fixed. The H1 table reports means ± sample standard deviations across three seeds. Balanced accuracy averages recall equally over all seven diagnoses. Melanoma recall is the fraction of true melanoma images classified as melanoma.

### H1: which model classifies best

| Model | Balanced accuracy, val | Balanced accuracy, test | Melanoma recall, val | Melanoma recall, test |
|---|---:|---:|---:|---:|
| Scratch CNN | 0.5825 ± 0.0493 | 0.5297 ± 0.0808 | 0.6024 ± 0.0392 | 0.6238 ± 0.0487 |
| EfficientNetB0 | 0.7105 ± 0.0144 | 0.6811 ± 0.0170 | 0.6039 ± 0.0360 | 0.6725 ± 0.0211 |
| BiomedCLIP head | 0.6180 ± 0.0387 | 0.5643 ± 0.0249 | 0.4753 ± 0.0616 | 0.4678 ± 0.0819 |
| MONET head | 0.7286 ± 0.0213 | 0.7159 ± 0.0191 | 0.6966 ± 0.0144 | 0.7583 ± 0.0389 |

**H1 is supported.** EfficientNet's mean balanced accuracy is 12.8 points above the scratch CNN's on validation and 15.1 points above it on test. MONET is highest on both, and above BiomedCLIP by 11.1 points on validation and 15.2 points on test.

Sources: validation from `results/predictions/*_val.csv`, test from [results/final_test/summary.csv](results/final_test/summary.csv).

### H2: does doubt point at mistakes

For each model, we rank its images by a doubt score and measure with AUROC how well the ranking puts the model's mistakes first. We compare six scores. All of them rank the same seed-0 mistakes.

- **Softmax doubt:** 1 minus the top probability of seed 0. This is the baseline.
- **Seed MI and model MI:** mutual information across the 3 seeds of one model, or across the 4 models.
- **Seed entropy:** entropy of one model's prediction averaged over its 3 seeds.
- **Seed vote and model vote:** the share of seeds, or of models, that vote for a different class than the most common vote.

Per-class comparisons where the score beat softmax doubt (4 models x 7 classes = 28):

| Score | Validation | Test |
|---|---:|---:|
| Seed MI | 4 / 28 | 4 / 28 |
| Model MI | 9 / 28 | 7 / 28 |
| Seed entropy | 12 / 28 | 15 / 28 |
| Seed vote | 3 / 28 | 1 / 28 |
| Model vote | 16 / 28 | 12 / 28 |

Overall test AUROC (all classes together):

| Model | Softmax | Seed MI | Seed entropy | Seed vote | Model MI | Model vote |
|---|---:|---:|---:|---:|---:|---:|
| Scratch CNN | 0.7462 | 0.6513 | 0.7426 | 0.6695 | 0.7483 | 0.8030 |
| EfficientNetB0 | 0.8233 | 0.7316 | 0.8228 | 0.5927 | 0.7050 | 0.7798 |
| BiomedCLIP head | 0.7820 | 0.6815 | 0.7854 | 0.7151 | 0.7358 | 0.7860 |
| MONET head | 0.8238 | 0.7506 | 0.8325 | 0.6667 | 0.6580 | 0.7556 |

**H2 is not supported for mutual information.** Seed MI and model MI beat softmax doubt in few comparisons. Seed MI never beats it overall, and model MI only narrowly beats it for the scratch CNN on test (0.7483 vs 0.7462). Two simpler ensemble scores did better. Seed entropy beat softmax doubt in 15 of 28 test comparisons and overall for BiomedCLIP and MONET. Model vote beat it in 12 of 28 and overall for the scratch CNN (0.8030 vs 0.7462) and BiomedCLIP.

Sources: validation from [results/auroc_per_class.csv](results/auroc_per_class.csv) (see [results/doubt_results.md](results/doubt_results.md)), test from [results/final_test/error_detection.csv](results/final_test/error_detection.csv) (see [results/final_test/README.md](results/final_test/README.md)). Figures: [auroc_per_class.png](figures/auroc_per_class.png), [referral_curves.png](figures/referral_curves.png).

### H3: do heatmaps fall inside the lesion

TODO after #50.

### Occlusion maps and nearest neighbors

TODO after #48.

### Unsure cases

TODO after #20.

All figures are in [figures/](figures/).

## Limitations

- **Validation vs test.** We made all choices on the validation set. The test set was scored once at the end. All four models have a lower mean balanced accuracy on test than on validation, for example 0.5825 to 0.5297 for the scratch CNN.
- **Who is in the data.** HAM10000 comes from a few clinics and mostly shows fair skin. The results may not hold for darker skin or other cameras.
- **Class weights.** We trained with class weights so the rare classes count more. This shifts the predicted probabilities, so they are not calibrated chances.
- **No test-time augmentation.** Doubt from test-time augmentation (#35) was cut for time.
- **Epoch cap.** 3 of the 6 CNN runs stopped at the epoch cap instead of by early stopping: scratch CNN seed 0 (50 of 50 epochs) and EfficientNet seeds 0 and 1 (40 of 40 stage 2 epochs). They might have improved with more epochs. Source: `results/histories/`.
- **Test check tolerance.** Before scoring the test set, each model had to reproduce its validation probabilities. On the laptop CPU, the EfficientNet checkpoints differed by up to 0.00077, so the tolerance was widened from 1e-4 (absolute and relative) to an absolute 1e-3. This was done on validation only, before any test scoring (see #21 and [results/final_test/README.md](results/final_test/README.md)).

## How we worked and used AI

- Every change started as a GitHub issue made from a template (feature, experiment or chore).
- One branch and one pull request per issue. Nobody pushes to `main`.
- `main` is protected: every PR needs one approval from someone other than the last person who pushed, and force pushes are blocked.
- [AGENTS.md](AGENTS.md) holds the rules our coding agents follow.

Each of us recorded the AI tools we used in commits (`Co-authored-by` lines) and in the "Coding model" section of our pull requests:

- **Danny:** Claude Code with Claude Opus. Commits carry `Co-authored-by: Claude Opus 5.5 <noreply@anthropic.com>` (early ones `Co-authored-by: Claude <noreply@anthropic.com>`). PR #30: "Claude Code with Claude Opus 5.5."
- **Jachin:** OpenAI Codex. Commits carry `Co-authored-by: Codex (GPT-6) <noreply@openai.com>`. PR #51: "Coding assistance from OpenAI Codex (GPT-6)." PR #33: "OpenAI Codex (GPT-6 and GPT-6.2 Sol)". PR #40: "OpenAI Codex (GPT-6.2 Astra)".
- **Ofri:** ChatGPT. PR #44: "ChatGPT with GPT-6 (assisted with implementation, debugging, and testing)." PR #31: "OpenAI ChatGPT (GPT-6), used for AI-assisted implementation and debugging." Commit 20dd914 carries `Co-authored-by: GPT-6`.

## Team

- Danny Lenney ([@dannylenney](https://github.com/dannylenney))
- Jachin Choi ([@jachin-choi](https://github.com/jachin-choi))
- Ofri Geva ([@ofrigeva](https://github.com/ofrigeva))
