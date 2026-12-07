# Does a skin-lesion model know when it might be wrong?

<!-- Draft for #22. Every number has an HTML comment saying which committed file or Results comment it comes from. -->

## The problem

A dermatologist looking at a mole through a dermatoscope (a magnifying lens with its own light) has to decide whether it is harmless or something like melanoma, a dangerous skin cancer. Computer models can learn this from photos, and they often score well. But a model that is right most of the time is only useful if we also know when not to trust it. In this project we trained four image models to name the diagnosis of a skin lesion, and then asked two questions. Can a model tell when it is unsure? And when it gives an answer, is it looking at the lesion or at something else in the photo?

## The data

We used HAM10000, a public collection of 10,015 dermatoscope photos of skin lesions from two clinics (Tschandl et al., 2018). Each photo has one of seven diagnoses. Melanoma is one of them. Moles (the medical name is melanocytic nevi) are another.
<!-- 10,015 images, 7 diagnoses: notebooks/00_eda.ipynb, Findings cell. -->

The seven diagnoses are very unevenly represented. Moles make up 6,705 of the 10,015 photos (67.0%). The rarest diagnosis, dermatofibroma, has only 115 photos (1.1%). Melanoma has 1,113.
<!-- Counts and percentages: notebooks/00_eda.ipynb, Findings cell (match Tschandl et al., Table 1). -->

![Number of training photos for each of the seven diagnoses](../results/figures/eda_class_counts.png)

| Diagnosis | Short name | Photos |
|---|---|---:|
| Actinic keratosis and intraepithelial carcinoma | akiec | 327 |
| Basal cell carcinoma | bcc | 514 |
| Benign keratosis-like lesion | bkl | 1,099 |
| Dermatofibroma | df | 115 |
| Melanoma | mel | 1,113 |
| Melanocytic nevus (mole) | nv | 6,705 |
| Vascular lesion | vasc | 142 |
<!-- notebooks/00_eda.ipynb, Findings cell, "Training images" column. -->

This imbalance matters. A model that answered "mole" for every photo would be right 67% of the time and still be useless. So instead of plain accuracy we report balanced accuracy. It is the average of the hit rates for the seven diagnoses, so a rare diagnosis counts as much as a common one. The lazy "always mole" model would get a balanced accuracy of about 0.14 (one in seven). We also report melanoma recall, the share of real melanomas that a model labels as melanoma.

Some lesions were photographed more than once. The 10,015 photos show 7,470 different lesions, and 1,956 lesions have between two and six photos. If one photo of a lesion ends up in the training data and another photo of the same lesion in the data we test on, the model can score well just by recognizing that lesion again. To avoid this, we split by lesion, not by photo. Every photo of a lesion goes to the same side. That gave us 8,011 photos to train on and 2,004 photos to check the models on (the validation set). All results below are on these 2,004 validation photos.
<!-- 7,470 lesions, 1,956 multi-image, up to six: notebooks/00_eda.ipynb, Findings cell. 8,011 / 2,004: results/splits/train_val_split.csv. -->

## The four models

We compared four models. Two are CNNs (convolutional neural networks), a type of model that scans an image with many small filters and combines what they find into a diagnosis.

The first CNN is small and learned only from our 8,011 training photos. We call it the scratch CNN, because it starts from nothing. The second is EfficientNetB0 (Tan and Le, 2019), a larger CNN that had already learned general visual features from ImageNet, a big collection of everyday photos. We then fine-tuned it on our skin photos in two steps. First we trained only its last layer. Then we also let its top layers adjust, slowly. Both CNNs end in the same final layer, so the comparison is about the part that looks at the image.
<!-- Model setup: #14 plan comment and Results comment, PR #42. 8,011: results/splits/train_val_split.csv. -->

**What went wrong first.** Our first run of the scratch CNN stopped training far too early. A model trains in rounds, and we told it to stop once it had gone five rounds without improving on the validation photos. The validation score jumped around so much between rounds that the model stopped before it had learned much. Its balanced accuracy was between 0.26 and 0.45 across three runs, and one run kept its very first round as its best. Two changes fixed this. We made each training step smaller (a learning rate of 0.0003 instead of 0.001), and we let it wait ten rounds without improvement instead of five. With those changes the scratch CNN reached a mean balanced accuracy of 0.58.
<!-- First run 0.3685 / 0.2605 / 0.4480, seed 1 best epoch 1, lr 0.0003, patience 10, mean 0.5825: #13 Results comment. -->

> TODO (Ofri): one paragraph on the two frozen-encoder models, BiomedCLIP and MONET with a small Keras head on their saved embeddings, in plain words.

### Which model is best? (H1)

Every model was trained three times with different random starting points (seeds), so we report the mean of the three runs.

| Model | Balanced accuracy | Melanoma recall |
|---|---:|---:|
| Scratch CNN | 0.583 | 0.602 |
| EfficientNetB0 (fine-tuned) | 0.711 | 0.604 |
| BiomedCLIP + small head | 0.618 | 0.475 |
| MONET + small head | 0.729 | 0.697 |
<!-- Means of 3 seeds, rounded to 3 decimals: #15 Results comment (0.5825 / 0.6024, 0.7105 / 0.6039, 0.6180 / 0.4753, 0.7286 / 0.6966), from results/predictions/<model>_seed{0,1,2}_val.csv. -->

Our first hypothesis (H1) was that the pretrained EfficientNet would beat the scratch CNN. It did, and so did the other two pretrained models. All three have a higher balanced accuracy than the scratch CNN.

MONET, a model pretrained on dermatology images, came out on top at 0.729, just ahead of EfficientNet at 0.711. It was also the only model that was clearly better at finding melanoma. It caught about 70% of the melanomas, and each of its three runs did better than the best run of any other model. The two CNNs caught about 60%. BiomedCLIP, pretrained on general medical images, landed between the two CNNs on balanced accuracy, but it had the lowest melanoma recall of all four models (0.475).
<!-- "every MONET seed above the best seed of any other model": #15 Results comment (MONET mel 0.6861 / 0.7130 / 0.6906, best other seed 0.6457). -->

These are validation numbers. The final numbers on the official ISIC 2018 test set come from #21.

> TODO (Jachin): test-set results (#21).

## Does a model know when it's unsure? (H2)

A model gives a probability for each diagnosis. The simplest sign of doubt is how low its top probability is. If it says "mole, 55%", it is less sure than if it says "mole, 99%". We call this softmax doubt.

Our second hypothesis (H2) was that a different sign of doubt would work better: disagreement. We trained each model three times, and we also have four different models. If the copies or the models disagree about a photo, that photo might be a hard one. We measured this disagreement with a number called mutual information (MI). It is zero when all copies give the same answer with the same confidence, and grows as they disagree.

To compare the two, we asked how well each doubt score separates a model's mistakes from its correct answers. The measure for this is AUROC. Pick one photo the model got wrong and one it got right. AUROC is the chance that the doubt score is higher for the wrong one. 0.5 means the score is no better than a coin flip, and 1.0 means it always ranks the mistake as more doubtful.

| Model | Softmax doubt | Disagreement across 3 seeds (MI) | Disagreement across 4 models (MI) |
|---|---:|---:|---:|
| Scratch CNN | 0.797 | 0.706 | 0.755 |
| EfficientNetB0 | 0.826 | 0.731 | 0.675 |
| BiomedCLIP + head | 0.808 | 0.659 | 0.734 |
| MONET + head | 0.843 | 0.771 | 0.689 |
<!-- Overall AUROC against each model's seed 0 mistakes, rounded to 3 decimals: results/doubt_results.md table (0.7969 / 0.7061 / 0.7552, 0.8255 / 0.7309 / 0.6751, 0.8076 / 0.6594 / 0.7342, 0.8431 / 0.7706 / 0.6889), from results/auroc_per_class.csv. -->

For every model, plain softmax doubt was better at finding mistakes than either mutual information score. We also checked each diagnosis on its own, which gives 28 comparisons (4 models times 7 diagnoses). Mutual information across seeds beat softmax doubt in only 4 of the 28. Mutual information across models did so in 9 of the 28.
<!-- 4 of 28, 9 of 28, softmax higher overall for every model: results/doubt_results.md. -->

![For each model and diagnosis, how well each doubt score finds mistakes (AUROC)](../results/figures/auroc_per_class.png)

So H2 was mostly not supported. That is still a useful result. A model's own confidence turned out to be a good warning sign, and it costs nothing extra. Measuring disagreement with mutual information, across several copies or several models, did not find mistakes better on our data. Simpler ways of measuring disagreement, such as counting how often the models vote differently, did better in some comparisons. We leave those for the final results. If a clinic wanted a model to flag photos for a human to check, a single model's confidence would be the place to start.

> TODO (Jachin): referral curve paragraph if we keep it (results/figures/referral_curves.png).

## The unsure cases

> TODO (Ofri): the gallery of unsure cases.

## Can the models explain themselves?

### Heatmaps (Grad-CAM)

For the two CNNs we made heatmaps with Grad-CAM (Selvaraju et al., 2017). A heatmap colors the parts of the photo that pushed the model towards its answer. Red means "this area mattered most", blue means "this area hardly mattered". It does not tell us why the model decided, only where it looked.
<!-- Grad-CAM on all 2,004 validation images, seed 0 scratch CNN and EfficientNet: #18 Results comment, PR #46. -->

![Six validation photos with the heatmaps of both CNNs](../results/figures/grad_cam_examples.png)

The figure shows six validation photos. Each row is one photo, then the scratch CNN's heatmap, then EfficientNet's. A green title means the model was right, a red title means it was wrong. The number is the model's top probability.

Two rows stand out. In row 4 (photo ISIC_0028948, a mole), both models are right and give it a probability of 1.00 (rounded). But EfficientNet's heatmap covers the whole photo, including the skin around the lesion, while the scratch CNN's heatmap stays on the lesion. In row 2 (photo ISIC_0032653, a melanoma that both models missed), the scratch CNN lights up the dark round border that the dermatoscope leaves around the photo, not only the lesion.
<!-- Row contents and probabilities: results/figures/grad_cam_examples.png and the PR #46 body. -->

These are single examples, so they show what can happen, not how often. Issue #38 checks this across all 2,004 validation photos by measuring how much of each heatmap falls inside the lesion.

### Occlusion

> TODO (Ofri): occlusion maps.

### Does the heatmap stay on the lesion? (H3)

> TODO (Jachin): the lesion-mask check (#38, H3).

### Why we dropped text explanations

> TODO: why text explanations were dropped and what replaced them (required by #22, see docs/plan.md).

## Limitations

> TODO: not a medical device. HAM10000 is mostly fair skin from two clinics. Only about half the labels are confirmed by histopathology (5,340 of 10,015 photos, notebooks/00_eda.ipynb). The scratch CNN's seed 0 and EfficientNet's seeds 0 and 1 hit their epoch caps while training loss was still falling (#13 and #14 Results), so they may be slightly under-trained. H1 and H2 numbers here are validation numbers.

## How we used AI

> TODO

## Sources

- Tschandl, P., Rosendahl, C. and Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data 5, 180161.
- Tan, M. and Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. ICML 2019.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV 2017.

> TODO: the HAM10000 lesion masks, ISIC (Codella et al., 2018), MONET, BiomedCLIP, and any code we took from elsewhere.
