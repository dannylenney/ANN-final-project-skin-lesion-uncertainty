# Preliminary H2 results on validation

Run `python -m src.evaluate --cnn-only` from the repository root. The input is the three committed validation prediction files per CNN. Seed 0 defines the predicted diagnosis for every measure, so each comparison uses identical errors. All files are aligned by image ID to the committed validation split.

| Model | Softmax AUROC overall | Across-seed MI AUROC overall | Classes with higher MI AUROC |
|---|---:|---:|---|
| Scratch CNN | 0.7969 | 0.7061 | mel (1 of 7) |
| EfficientNet | 0.8255 | 0.7309 | df (1 of 7) |

**H2 is mixed for the two CNNs.** The differences describe this validation set. See the AUROC CSV for class counts and error counts. The referral CSV reports macro recall among retained images, overall and by true class, against 200 random referral orders. Referral ranges from 0% to 50% in steps of 10%, rounded down to a whole image. Score ties are broken by a reproducible shuffle. A missing outcome makes AUROC undefined. An empty retained class makes balanced accuracy undefined.

Run `python -m src.evaluate` for the four-model analysis once #15 provides all three validation seeds for each frozen encoder. Across-model MI and vote disagreement use four equally weighted seed-averaged probability vectors. The final H2 verdict is pending those inputs. Include TTA if #35 is complete at that point.
