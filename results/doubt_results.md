# Does disagreement find mistakes?

**H2: mixed on validation.** Across-seed mutual information ranked errors better than softmax doubt in 4 of 28 model/class comparisons. Across-model mutual information did so in 9 of 28. Softmax doubt had the higher overall AUROC for every model. These are descriptive comparisons on the committed validation split.

| Model | Softmax AUROC | Across-seed MI | Across-model MI |
|---|---:|---:|---:|
| Scratch CNN | 0.7969 | 0.7061 | 0.7552 |
| EfficientNet | 0.8255 | 0.7309 | 0.6751 |
| BiomedCLIP | 0.8076 | 0.6594 | 0.7342 |
| MONET | 0.8431 | 0.7706 | 0.6889 |

Run `python -m src.evaluate` from the repository root. For each model all six scores rank the same seed-0 mistakes on the same 2,004 images. Across-model scores use four equally weighted models after averaging each model's three seeds. Grouping is by true diagnosis. AUROC counts mistakes as positives and is undefined when either outcome is absent.

[AUROCs and sample counts](auroc_per_class.csv) · [Per-class figure](../figures/auroc_per_class.png)

Referral removes the most doubtful 0–50% of images in steps of 10%, rounding down to a whole image. The overall curve gives equal weight to each true class. Per-class curves report recall among retained examples of that diagnosis. The baseline averages 200 random referral orders. Ranking ties use a reproducible shuffle. Balanced accuracy is undefined when an original class has no retained images.

[Referral curves](../figures/referral_curves.png) · [Overall and per-class referral values](referral_curves.csv)
