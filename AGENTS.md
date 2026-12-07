# AGENTS.md

Rules for any coding agent working in this repo. Read this before every task.
Changes to this file go through a PR like any other change. When an agent repeats a mistake, add a rule.

## What this project does

We classify HAM10000 skin-lesion images into seven diagnoses using a scratch CNN, fine-tuned EfficientNetB0, and frozen BiomedCLIP and MONET image encoders with Keras heads.
We test whether mutual information across seeds or across the four models flags errors within each class, using single-run softmax doubt as the baseline.
Image-only explanations include Grad-CAM for the CNNs, occlusion maps, and nearest training images in embedding space. We check how much of each heatmap falls inside the lesion mask.
The full plan and task list are in docs/plan.md.

## Folder layout

```
data/              raw and processed data (NOT in git, see README for download)
embeddings/        saved encoder outputs as .npy (NOT in git)
src/               reusable Python code (data loading, splits, models, uncertainty, evaluation, explanations)
notebooks/         Colab or VSCode notebooks 00-08 that call code in src/
tests/             pytest tests for src/
figures/           all figures, make_figures.py and a README with the code behind each figure
results/splits/        the committed train/validation split (load it with load_split())
results/predictions/   per-image validation probabilities, <model>_seed<k>_val.csv
results/histories/     CNN training histories
results/runs/          run_info.json of Colab runs
results/final_test/    official ISIC 2018 test-set results (#21)
docs/              project plan and blog post
```

## Install, run, test

Local setup (VSCode), once per laptop:

```bash
conda create -n ann python=3.11
conda activate ann
pip install -r requirements.txt
pytest                      # run all tests
```

## Where code runs

- **VSCode on our laptops** for writing code, running tests and light experiments on saved embeddings.
- **Google Colab with a GPU** for heavy steps: running the encoders over all images and any long training runs.
- Colab notebooks check out one pinned commit (`TRAIN_COMMIT`, a full SHA) into its own folder and import `src/` from there, so a run always uses known code. Copy the setup cells of `notebooks/04_grad_cam.ipynb`: they stop if the checkout isn't clean or `src` was imported from another checkout.
- Each Colab run writes to a new folder, `results/runs/<name>_<YYYYMMDD-HHMM>_<commit>/` on Drive (`make_run_dir` in `src/runs.py`), and never overwrites an earlier run.
- Data location: locally in `data/raw/`, in Colab in Google Drive under `MyDrive/ANN-project/data/raw/`.

## Workflow

- Every change starts as a GitHub Issue made from a template (feature, experiment or chore).
- One issue = one branch = one PR. Keep PRs under about 300 changed lines; if bigger, split the issue.
- **Branch names:** `<type>/<issue-number>-<short-description>`, lowercase with hyphens.
  Types: `feature`, `experiment`, `fix`, `chore`, `docs`. Example: `feature/3-lesion-split`.
- **Commit messages:** Conventional Commits, `<type>: <short summary>` in the imperative, under 72 characters, with the issue number.
  Types: `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, plus `exp` for experiments. Example: `feat: add lesion-level train/val split (#3)`.
- **AI tools:** each of us uses a different tool (Claude Code, OpenAI Codex, ChatGPT). Always record the actual tool and model used in the issue, the PR's "Coding model" section and the commits' `Co-authored-by` lines, not a default.
- **Reviews:** when a PR is ready, post the link in the group WhatsApp. Whoever is free first reviews it. Nobody approves their own PR.

## Coding style and libraries

- Python 3. Classifiers and training use TensorFlow/Keras only.
- PyTorch (and open_clip) is allowed ONLY in the encoder step that turns images into embeddings. Everything after that reads saved `.npy` files.
- Use numpy, pandas, scikit-learn (metrics, splits) and matplotlib. Ask before adding any other library.
- Put reusable logic in `src/`, not in notebooks. Notebooks call functions; they do not define the core logic.
- Small functions with docstrings. Clear names (`train_loader`, not `tl`).
- Set random seeds (numpy, tensorflow) at the start of every training or evaluation run.

## Rules

- Never edit, move or delete anything in `data/` or `embeddings/`. Never commit them.
- Never hard-code file paths. Read the data folder from one setting (`DATA_DIR`) so the same code works locally and in Colab.
- Clear all notebook outputs before committing.
- Never commit API keys, tokens or passwords.
- Only change the files the issue asks for. If something else looks wrong, say so in the PR instead of fixing it.
- Always load the split with `load_split()`; never regenerate it.
- Always split train/validation by `lesion_id`. Never let the same lesion appear in two splits.
- Never train or tune on the official ISIC 2018 test set. It is only used by the final evaluation script.
- Do not use BatchNormalization in the classifier head (it behaves differently in training and prediction mode, which makes predictions harder to reproduce).
- Plan first: before writing code, list the steps and the files you will change, and wait for approval.
- End every commit you help write with a `Co-authored-by:` line naming the model, e.g. `Co-authored-by: Claude <noreply@anthropic.com>`.
- Do not invent functions, library features or numbers. If unsure whether something exists, say so.
