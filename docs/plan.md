# Project plan and roadmap

Last updated: Nov 24, 2026 (replaces the Nov 16 version).
**Due: blog post + GitHub repo, Tue Dec 8, 23:59.** Group presentation after that (date on Canvas).

## How to use this file

- Every task is **one GitHub issue**, one branch and one PR (a task can take two PRs if the code and the run are split, like #13).
- The issue's "Definition of done" is the source of truth. This file is the overview.
- If the plan changes, change this file in a PR, not just in the group chat.

---

## 1. What we're building

**Research question:** Which models know when they are unsure about a skin lesion, does that doubt point at real mistakes (especially for the rare classes), and can we explain the unsure cases from the image itself?

**Data:** HAM10000 (ISIC 2018 Task 3), 10,015 dermatoscope images, 7 diagnoses. Train/validation split by `lesion_id`, committed in `results/splits/train_val_split.csv` and always loaded with `load_split()`. The official ISIC 2018 test set (1,512 images) is used once, at the end. Lesion segmentation masks (Harvard Dataverse) are used to check the heatmaps.

**Main metric:** balanced accuracy, plus recall per class and melanoma sensitivity.

### Models (unchanged: 4 models)

| Model | Encoder | Training | Why |
|---|---|---|---|
| Scratch CNN | 5-block CNN, no pretraining | End to end at 224x224 | Shows what pretraining adds |
| EfficientNetB0 | ImageNet weights | Fine-tuned at 224x224 | Strong general baseline |
| BiomedCLIP | ViT, medical figure-caption pairs | Frozen + Keras head | General medical encoder |
| MONET | CLIP ViT-L/14, dermatology image-text pairs | Frozen + Keras head | Skin-specific encoder |

BiomedCLIP and MONET are used as **image encoders only**. They stay frozen so we test how good their image features are as-is (and to save GPU time); EfficientNet covers the fine-tuning comparison.

### Doubt measures

| Measure | Where | Role |
|---|---|---|
| Softmax confidence (1 - top probability) | Every model, one run | Baseline |
| Mutual information across seeds | Every model, 3 seeds | **Main:** disagreement between runs |
| Ensemble entropy across seeds | Every model, 3 seeds | Total doubt, for comparison |
| Mutual information across the 4 models | Seed-averaged predictions | **Main:** disagreement between models |
| Vote disagreement (seeds / models) | As above | Simple, easy to explain |
| Test-time augmentation (8 orientations) | All 4 models | Stretch: makes the frozen encoders part of the doubt |
| MC dropout | The 2 CNNs | Stretch |

Mutual information = entropy of the averaged probabilities minus the average entropy of each run. It is 0 when runs agree (even if they are all unsure) and grows as they disagree.

**Is doubt useful?** For every measure, overall and **per class**: error-detection AUROC, and a referral curve (balanced accuracy on the rest after sending the most doubtful X% to a doctor, vs sending a random X%).

### Explanations (images only)

| Explanation | Models | Used on |
|---|---|---|
| Grad-CAM heatmap | The 2 CNNs | All validation images |
| Occlusion map (grey square slid over the image, how much the prediction drops) | All 4 | A sample of about 150 validation images, including the gallery |
| Nearest neighbors (the 5 closest training images in embedding space) | All 4 | Gallery images |
| **Lesion-mask check:** share of the heatmap inside the lesion mask (0 to 1) | Wherever a heatmap exists | Tests H3 |

Masks get the same center-crop and resize as the images so heatmap and mask line up.

### Hypotheses

- **H1:** the fine-tuned EfficientNet beats the scratch CNN on balanced accuracy. Open questions: where the frozen medical encoders land, and whether skin-specific MONET beats general-medical BiomedCLIP.
- **H2:** within each class, disagreement (mutual information across seeds and across models) flags mistakes better than softmax confidence.
- **H3:** for correct, confident predictions, more of the heatmap falls inside the lesion than for wrong or unsure predictions.

### What changed and why

| Change | Why |
|---|---|
| Text explanations dropped (MONET/BiomedCLIP phrase scores, Derm7pt, old H3, #19 closed) | Checking text explanations properly needs hand-labeled concepts, which we can't do well in the time left. #9 showed mixed results (hair yes, ruler no, pigment network unclear). |
| MONET kept as an image encoder | It works (smoke test in PR #31), and MONET vs BiomedCLIP was Lorenzo's question. We now answer it with accuracy, doubt and heatmaps instead of text. |
| New explanations: occlusion, nearest neighbors, lesion-mask check | Image-only explanations for all 4 models, and a number (share inside the lesion) instead of only pictures, as Lorenzo suggested. |
| Mutual information added | Vote disagreement only takes a few values and entropy mixes "all unsure" with "runs disagree". Lorenzo's point was disagreement. |
| Test-time augmentation (stretch) | Seeds only change the head of the frozen encoders (Lorenzo's point about MC dropout applies to seeds too). |

---

## 2. Must-have vs stretch

| Must-have | Stretch (cut in this order if late) |
|---|---|
| 4 models x 3 seeds on the same split | 1. Test-time augmentation |
| Doubt measures incl. mutual information, per class | 2. MC dropout on the CNNs |
| Grad-CAM on the CNNs | 3. Nearest neighbors |
| Occlusion on a sample for all 4 models | 4. Occlusion for the frozen encoders (H3 on CNNs only) |
| Lesion-mask check (H3) | 5 seeds instead of 3 |
| Unsure-cases gallery | |
| One final test-set run | |
| Blog post, README, presentation | |

Never cut the final test run or the write-up.

---

## 3. Timeline

| Dates | Goal | Milestone |
|---|---|---|
| Nov 24-25 | Catch up Phase 1 | Docs updated, masks downloaded, embeddings for both encoders on Drive |
| Nov 24-29 | Models | All 4 models trained with 3 seeds, validation predictions saved |
| Nov 30-Dec 4 | Doubt and explanations | H2 and H3 answered on validation, gallery done |
| Dec 5 | Final test-set run | Test results frozen |
| Dec 5-8 | Write-up | Blog, README, presentation |

---

## 4. Issues

### Status and dependencies

| Issue | Task | Owner | Status | Needs | Unblocks |
|---|---|---|---|---|---|
| #5 | Download HAM10000 | Danny | Done | | |
| #8 | Data loader + split | Danny | Done | | |
| #9 | MONET vs BiomedCLIP concept check | Jachin | Done (text dropped) | | |
| #10 | BiomedCLIP encoder | Ofri | Done | | |
| #16 | Doubt scores | Jachin | Done (extended in #17) | | |
| #19 | Concept explanations | Ofri | Not planned | | |
| #26 | EDA | Jachin | In progress | Nothing | #22 |
| #34 | Update docs to this plan | Jachin | Ready | Nothing | #22, #23, #25 |
| #36 | Download lesion masks | Jachin | Ready | Nothing | #38 |
| #11 | Extract embeddings (BiomedCLIP + MONET) | Ofri | Ready | Nothing | #12, #37, #35 |
| #13 | Scratch CNN | Danny | In progress (PR #30) | Nothing | #14, #15, #18 |
| #12 | Keras heads (BiomedCLIP + MONET) | Danny | Waiting | #11 | #15, #37 |
| #14 | Fine-tuned EfficientNetB0 | Danny | Waiting | #13 | #15, #18 |
| #18 | Grad-CAM for the CNNs | Ofri | Waiting | #13, #14 | #38, #20 |
| #15 | Seed runs (4 models x 3 seeds) | Danny | Waiting | #12, #13, #14 | #17, #37, #38, #21 |
| #37 | Occlusion maps + nearest neighbors | Ofri | Waiting | #11, #15 | #38, #20 |
| #35 | Test-time augmentation doubt (stretch) | Ofri | Waiting | #11, #15 | #17 |
| #17 | Does doubt find mistakes? (+ mutual information) | Jachin | Waiting | #15, #16 | #38, #20, #21 |
| #38 | Lesion-mask check (H3) | Jachin | Waiting | #36, #17, #18, #37 | #20, #22 |
| #20 | Unsure-cases gallery | Jachin | Waiting | #17, #18, #37, #38 | #21, #22 |
| #21 | Final test-set run | Jachin | Waiting | #15, #17, #20 | #22, #23 |
| #22 | Blog post | Everyone | Waiting | #20, #21, #26, #34, #38 | #24, #25 |
| #23 | Final README | Everyone | Waiting | #21, #34 | #24 |
| #25 | Presentation | Everyone | Waiting | #22 | Nothing |
| #24 | Repo cleanup | Everyone | Waiting | #22, #23 | Nothing |

**Critical path:** #13, #14, #15, #17, #38, #20, #21, #22.

### Changes to existing issues

| Issue | Change |
|---|---|
| #11 | Extract embeddings for **BiomedCLIP and MONET** (train, val, test). Use a fresh Colab runtime with only the two encoder requirement files. |
| #12 | Train heads on **both** BiomedCLIP and MONET embeddings, each with a logistic regression baseline. |
| #13 | Plan matches the plan comment: 224x224, center-crop, 5 conv blocks, global average pooling, no normalization, flips + 90 degree rotations. Code in PR #30, Colab run in a second PR that closes #13. |
| #15 | 4 models x seeds [0, 1, 2] = 12 runs. H1 also answers MONET vs BiomedCLIP. |
| #17 | In scope: add `mutual_information` and input shape checks to `src/doubt.py`. Cross-model measures use all 4 models. Include TTA if #35 is done. |
| #20 | Gallery shows image, true vs predicted label, doubt, Grad-CAM (CNNs), occlusion (all 4), lesion outline, and nearest neighbors if done. No concepts. |
| #21 | All 4 models; report balanced accuracy, melanoma sensitivity and the H2 doubt measures. H3 stays on validation. |
| #22 | Explain why text explanations were dropped and what replaced them. Cite HAM10000, the masks, ISIC (Codella et al. 2018), MONET, BiomedCLIP, EfficientNet, Grad-CAM. |
| #24 | Also: fix the pandas `rsuffix` warning in `src/data.py`, move `SMOKE_TEST.md` to `docs/`, note in README that the MONET/BiomedCLIP text functions are unused, delete merged branches. |

### New issues

**#34 Update docs to this plan** [Chore] (Jachin)
- Done when:
  - [ ] `docs/plan.md` replaced with this plan
  - [ ] AGENTS.md "What this project does" describes 4 models, image-only explanations and mutual information, and has the rule "Always load the split with load_split(); never regenerate it"
  - [ ] README research question no longer says "in words", and the Data section points to `src/download_data.py` and the mask download

**#36 Download HAM10000 lesion masks** [Chore] (Jachin)
- Masks from Harvard Dataverse (doi:10.7910/DVN/DBW86T, terms of use must be accepted, so likely a manual download) into `MyDrive/ANN-project/data/raw/` and local `data/raw/`.
- Done when:
  - [ ] One mask per training image (10,015), matched by image ID (counted in code)
  - [ ] Masks are the same size as the images
  - [ ] Issue closed with the exact file name and where it is stored

**#37 Occlusion maps and nearest neighbors** [Feature] (Ofri)
- `src/explain.py`: `occlusion_map(predict_fn, image, patch, stride)` that works for any model (for the frozen encoders, predict_fn = encoder + head), and `nearest_neighbors(embeddings, query, k=5)`.
- Done when:
  - [ ] Unit tests on fake models (output shape and range; occluding the important area lowers the score)
  - [ ] Occlusion maps for about 150 validation images per model saved to Drive, with runtime recorded
  - [ ] Sample figure: one image, occlusion map per model, and its 5 nearest neighbors with their labels

**#38 Lesion-mask check (H3)** [Experiment] (Jachin)
- `src/explain.py`: `share_inside_mask(heatmap, mask)` (mask cropped and resized like the image).
- Done when:
  - [ ] Unit test on a hand-made heatmap and mask with a known answer
  - [ ] Table per model: average share inside the lesion for correct+confident vs wrong vs unsure
  - [ ] Figure `results/figures/heatmap_in_lesion.png`
  - [ ] H3 marked supported / not supported / mixed in Results

**#35 Test-time augmentation doubt** [Experiment, stretch] (Ofri)
- Predictions for the 8 orientations of each validation image (re-embed for the frozen encoders), and a TTA doubt score in `src/doubt.py`.
- Done when:
  - [ ] TTA prediction files for all 4 models in the shared format (one file per orientation, or one long file)
  - [ ] TTA doubt included in #17's AUROC table
- First thing to cut if the timeline slips.

---

## 5. Shared conventions

- **Class order:** `akiec, bcc, bkl, df, mel, nv, vasc`.
- **Split:** always `load_split()`; never `make_split()`.
- **Seeds:** `[0, 1, 2]`; call `set_seed(seed)` before building the model.
- **Prediction files:** `results/predictions/<model>_seed<k>_<split>.csv`, columns `image_id, label, p_akiec ... p_vasc`. Model names: `scratch_cnn, imagenet_cnn, biomedclip, monet`.
- **Image preprocessing:** center-crop to a square, resize to 224 (same for masks).
- **Embeddings and heatmaps:** on Drive (`MyDrive/ANN-project/`), never in git.
- **Figures:** `results/figures/`, PNG, titles and axis labels a non-technical reader understands.

## 6. Workflow habits (graded)

- One issue, one branch, one PR; PRs under ~300 changed lines (say why if over).
- Plan comment on the issue before starting; write down what we rejected from the AI and why.
- Reviews run the "How to test" steps and say what was checked.
- Every AI-assisted commit ends with a Co-authored-by line.
- Notebook outputs cleared before committing.

## 7. Open questions

- Presentation date and blog format (Canvas).
- Do the Dataverse masks download cleanly from Colab, or only by hand? (#36)
- For the frozen encoders, is TTA enough to answer Lorenzo's point about doubt only measuring the head? (Ask Lorenzo)

## 8. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Colab GPU limits slow the 12 seed runs | Run the CNNs first; heads train in minutes |
| Masks not downloadable | Hand-check 50 images instead; H3 becomes qualitative |
| Occlusion too slow for the ViTs | Smaller sample (50 images), larger stride |
| Running late | Cut from the stretch column in order |
