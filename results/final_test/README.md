# Official ISIC 2018 Task 3 results

The final evaluation scored 1,512 official images once using TensorFlow/Keras on a Mac CPU. It used the same four trained models, with three checkpoints per model. The evaluation code was frozen at `b51e3158ebe1419dfe3b36fca4b96d11c258a4b9`. The [evaluation notebook](../../notebooks/07_final_test.ipynb) contains the validation gate and scoring steps. See the [frozen protocol and CPU acceptance criterion](https://github.com/dannylenney/ANN-final-project-skin-lesion-uncertainty/issues/21#issuecomment-7490341263).

| Model | Balanced accuracy, mean ± sample SD | Melanoma sensitivity, mean ± sample SD | Softmax AUROC | Seed MI | Seed entropy | Seed vote | Model MI | Model vote |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch CNN | 0.5297 ± 0.0808 | 0.6238 ± 0.0487 | 0.7462 | 0.6513 | 0.7426 | 0.6695 | 0.7483 | 0.8030 |
| EfficientNet | 0.6811 ± 0.0170 | 0.6725 ± 0.0211 | 0.8233 | 0.7316 | 0.8228 | 0.5927 | 0.7050 | 0.7798 |
| BiomedCLIP | 0.5643 ± 0.0249 | 0.4678 ± 0.0819 | 0.7820 | 0.6815 | 0.7854 | 0.7151 | 0.7358 | 0.7860 |
| MONET | 0.7159 ± 0.0191 | 0.7583 ± 0.0389 | 0.8238 | 0.7506 | 0.8325 | 0.6667 | 0.6580 | 0.7556 |

**H1 supported.** EfficientNet’s mean balanced accuracy exceeded the scratch CNN’s by 15.1 percentage points. MONET had the highest mean balanced accuracy and melanoma sensitivity, and exceeded BiomedCLIP’s mean balanced accuracy by 15.2 points.

**H2 mixed, with limited support.** Across-seed mutual information (MI) beat softmax doubt in 4 of 28 model–true-class comparisons. Across-model MI beat it in 7 of 28 and narrowly beat it for the scratch CNN overall. Seed entropy beat softmax doubt in 15 of 28 class comparisons and overall for BiomedCLIP and MONET. Model vote beat it in 12 of 28 class comparisons and overall for the scratch CNN (0.8030 vs 0.7462) and BiomedCLIP. All six AUROCs use each model’s seed-0 mistakes as the target, as in #17.

- **Seed entropy** measures the entropy of the class probabilities averaged across the three seeds.
- **Seed vote** measures the fraction of seed predictions outside the most-voted class.
- **Model vote** measures the fraction of model predictions outside the most-voted class. Each model casts one vote using its seed-averaged probabilities.

## Validation checks and run provenance

The original validation gate used an absolute tolerance of `1e-4` and a relative tolerance of `1e-4`. On the Mac CPU, all three EfficientNet checkpoints failed that probability check. The largest absolute probability difference was `0.00077`, and every predicted class matched. Before any official test scoring, we set the validation-only gate to an absolute tolerance of `1e-3` and zero relative tolerance. All 12 checkpoints passed. The recovered BiomedCLIP and MONET heads came from the `*_recovery_*` runs and matched the committed validation probabilities within `1.3e-6` with zero predicted-class changes.

A separate Mac preflight compared every checkpoint’s output with the committed validation CSVs by image ID. The official run copied that audit into `checkpoint_checks.csv`. Its `max_abs` and `mean_abs` columns summarize probability differences, and `affected_images` counts images exceeding the original tolerance. The `passed` column applies the amended gate. A separate local capture wrote `provenance.json` with the evaluation commit, CPU runtime and library versions, SHA-256 hashes of the checkpoints and recorded inputs, and the amended tolerance.

[Per-seed metrics](per_seed.csv) · [AUROCs and counts](error_detection.csv) · [Validation checkpoint checks](checkpoint_checks.csv) · [Run provenance](provenance.json)

An independent pass over the saved probabilities reproduced the 12 sets of class recalls and 192 AUROCs. No model or evaluation settings were changed after scoring.

[Download all 12 prediction CSVs](predictions.zip). Each contains 1,512 rows. The archive is byte-for-byte identical to the saved CSVs and contains only the prediction tables. Archive SHA-256 is `7f56ab9feb3d1cbda97278c55ec54090b2c40798f243e4d4f77c1d3e80ab27ac`.
