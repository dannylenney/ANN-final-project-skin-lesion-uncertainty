# Official ISIC 2018 Task 3 results

The final evaluation scored 1,512 official images once with four frozen models and three seeds per model, using TensorFlow/Keras on a Mac CPU. The evaluation code was frozen at `b51e3158ebe1419dfe3b36fca4b96d11c258a4b9`. The [evaluation notebook](../../notebooks/07_final_test.ipynb) contains the validation gate and scoring steps. See the [frozen protocol and CPU acceptance criterion](https://github.com/dannylenney/ANN-final-project-skin-lesion-uncertainty/issues/21#issuecomment-7490341263).

| Model | Balanced accuracy, mean ± sample SD | Melanoma sensitivity, mean ± sample SD | Softmax AUROC | Seed MI | Seed entropy | Seed vote | Model MI | Model vote |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch CNN | 0.5297 ± 0.0808 | 0.6238 ± 0.0487 | 0.7462 | 0.6513 | 0.7426 | 0.6695 | 0.7483 | 0.8030 |
| EfficientNet | 0.6811 ± 0.0170 | 0.6725 ± 0.0211 | 0.8233 | 0.7316 | 0.8228 | 0.5927 | 0.7050 | 0.7798 |
| BiomedCLIP | 0.5643 ± 0.0249 | 0.4678 ± 0.0819 | 0.7820 | 0.6815 | 0.7854 | 0.7151 | 0.7358 | 0.7860 |
| MONET | 0.7159 ± 0.0191 | 0.7583 ± 0.0389 | 0.8238 | 0.7506 | 0.8325 | 0.6667 | 0.6580 | 0.7556 |

**H1 supported.** EfficientNet’s mean balanced accuracy exceeded the scratch CNN’s by 15.1 percentage points. MONET had the highest mean balanced accuracy and melanoma sensitivity, and exceeded BiomedCLIP’s mean balanced accuracy by 15.2 points.

**H2 mixed, with limited support.** In the 28 model–true-class comparisons, across-seed MI beat softmax doubt in 4, and across-model MI in 7. Softmax doubt is the stronger overall baseline for most comparisons. Across-model MI narrowly beat it for the scratch CNN overall. All six AUROCs use each model’s seed-0 mistakes as the target, as in #17.

[Per-seed metrics](per_seed.csv) · [AUROCs and counts](error_detection.csv) · [Validation checkpoint checks](checkpoint_checks.csv) · [Run provenance](provenance.json)

An independent pass over the saved probabilities reproduced the 12 sets of class recalls and 192 AUROCs. No model or evaluation settings were changed after scoring.

[Download all 12 prediction CSVs](predictions.zip). Each contains 1,512 rows. The archive is byte-for-byte identical to the saved CSVs and contains only the prediction tables. Archive SHA-256 is `7f56ab9feb3d1cbda97278c55ec54090b2c40798f243e4d4f77c1d3e80ab27ac`.
