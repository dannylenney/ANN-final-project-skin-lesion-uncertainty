# Can AI tell when it is unsure about a skin lesion?

*Comparing four image-classification models, testing whether uncertainty can flag mistakes, and looking at what the models pay attention to.*

## The problem: a prediction is not the whole story

Imagine an AI system looking at a photograph of a skin lesion. It predicts that the lesion belongs to one of seven diagnostic categories. But how much should anyone trust that prediction?

A model can make a confident prediction and still be wrong. In a medical setting, knowing when a model might be mistaken could be just as important as knowing how often it gets the answer right.

Our project investigates two related questions: **How well can different AI models classify skin lesions, and can their uncertainty help identify predictions that deserve a closer look?** We also investigate whether visual explanations can help us understand what the models are responding to.

This is a research experiment, not a diagnostic system. Our goal is to understand the strengths and weaknesses of different approaches—not to replace medical expertise.

## The data: thousands of photographs, seven diagnoses

We used HAM10000, a publicly available collection of 10,015 dermatoscopic images covering seven categories of skin lesions. Dermatoscopic images are close-up photographs taken using a specialized device that makes structures in the skin easier to see.

The seven categories include melanoma, melanocytic nevi (commonly called moles), basal cell carcinoma, and four other types of lesions. The dataset is notably imbalanced: nevi account for 66.9% of the training images, while some of the other categories are much less common.

We divided the training data into a training set and a validation set, keeping images of the same lesion together. We used the validation set to compare models and investigate uncertainty. We then evaluated the final models once on the separate official ISIC 2018 test set, containing 1,512 images.

HAM10000 is useful for research, but it does not represent every patient or every clinical setting. The images came from two clinical sources and mostly represent fair skin.

These details matter: a model trained on this dataset may not work equally well on people with different skin tones, images taken with different equipment, or data collected in other settings. In addition, only about half of the image labels were confirmed through histopathology, a process in which tissue is examined under a microscope: 5,340 images, or 53.3%. The remaining labels were established through other methods, including follow-up examinations and expert consensus.

## Four ways to teach a computer to recognize lesions

We compared four models. Each received the same classification task: assign an image to one of the seven categories.

| Model | What it does |
|---|---|
| Scratch CNN | A convolutional neural network trained from scratch on our skin-lesion images. |
| EfficientNetB0 | A model first trained on general images, then fine-tuned for skin-lesion classification. |
| BiomedCLIP | A model pretrained on biomedical image-and-text pairs. We used its image encoder with a small classification head. |
| MONET | A model pretrained on dermatology images and medical descriptions. We also used its image encoder with a classification head. |

The two pretrained vision-language models, BiomedCLIP and MONET, were used as image encoders only. We did not use their text encoders to generate diagnoses or explanations.

We trained each model using three different random seeds. In simple terms, this means repeating the training process three times to see whether the results are consistent rather than relying on one run.

## Which models performed best?

We evaluated the models using **balanced accuracy**. Ordinary accuracy can be misleading when one category is much more common than others. Balanced accuracy gives each diagnosis equal importance by averaging performance across the seven categories.

We also measured melanoma sensitivity: how often the model correctly identified images labelled as melanoma.

On the official test set, the results were:

| Model | Balanced accuracy (mean ± SD) | Melanoma sensitivity (mean ± SD) |
|---|---:|---:|
| Scratch CNN | 0.5297 ± 0.0808 | 0.6238 ± 0.0487 |
| EfficientNetB0 | 0.6811 ± 0.0170 | 0.6725 ± 0.0211 |
| BiomedCLIP | 0.5643 ± 0.0249 | 0.4678 ± 0.0819 |
| MONET | **0.7159 ± 0.0191** | **0.7583 ± 0.0389** |

The results supported our first hypothesis: EfficientNet performed better than the CNN trained from scratch. MONET achieved the highest mean balanced accuracy and melanoma sensitivity among the four models.

This does not mean MONET is ready for clinical use. It means that, in this particular experiment and on this particular test set, it performed best according to the metrics we selected.

## Can a model recognize when it might be wrong?

A model's output includes probabilities for each possible category. When one category receives a much higher probability than the others, the model appears more confident. When the probabilities are closer together, the prediction appears more uncertain.

We tested whether uncertainty scores could help rank incorrect predictions above correct ones. We also investigated whether different training runs or different models disagreeing with each other could provide a useful warning.

One way to measure this is an **AUROC score**. It measures how well an uncertainty score separates incorrect predictions from correct ones. A higher score means the uncertainty ranking does a better job of putting mistakes near the top.

Our results did not support the idea that mutual information was consistently better than ordinary probability-based uncertainty. We compared these approaches with softmax doubt: one minus the highest probability assigned by the model. We also tested whether disagreement between different training runs or different models could provide a useful warning. On the official test set, mutual information across training seeds beat the ordinary uncertainty measure in only 4 of 28 model-and-diagnosis comparisons. Mutual information across models did so in 7 of 28.

Some simpler approaches, including prediction entropy and model voting, performed better in several comparisons. The main lesson is that disagreement between models can be informative, but it is not automatically a better warning signal.

We also used **referral curves** to explore a practical question: if we set aside the predictions a model is most uncertain about, how does its performance change on the remaining images? The curves compare this strategy with setting aside images at random.

[Referral curves](../figures/referral_curves.png)

This is a way to study a possible human-review workflow, not evidence that the models can safely decide which patients do or do not need medical attention.

## Looking more closely at uncertain cases

Overall scores can hide individual failures. We therefore created a gallery of validation images that the models found especially uncertain.

The gallery lets us compare the actual images with the models' predicted categories and visual explanations. It also helps show that uncertainty does not always mean the same thing: a model can be unsure and correct, or confident and wrong.

![The three most doubtful validation images for each diagnosis](../figures/unsure_gallery.png)

For 9 of these 21 images, the averaged prediction of all four models was wrong. All nine are dermatofibromas, melanomas, nevi or vascular lesions.

## Can we see what the models are paying attention to?

A prediction tells us what a model decided, but not which parts of an image influenced that decision. We explored several image-based methods to investigate this.

### Grad-CAM: highlighting influential regions

Grad-CAM produces a heatmap showing which regions of an image contributed to a CNN's prediction. We applied it to the scratch CNN and EfficientNet.

We also compared the heatmaps with lesion segmentation masks: outlines that indicate where the lesion is located in the original image. This allowed us to measure how much of a heatmap fell inside the lesion.

The results were mixed. For the scratch CNN, the average share inside the lesion was 70.8% for correct, confident predictions, 58.3% for wrong predictions, and 54.2% for unsure predictions. EfficientNet showed a different pattern: 40.1%, 50.6%, and 46.9%, respectively.

In other words, the scratch CNN showed the pattern we expected, but EfficientNet did not. The results do not establish that the models consistently focus on the lesion itself. A heatmap is also not a complete explanation of how a model works.

[Grad-CAM examples](../figures/grad_cam_examples.png)

### Occlusion: what happens when part of an image is hidden?

We also used occlusion maps. The idea is straightforward: cover a small square of an image, move it across different locations, and measure how the model's prediction changes.

If hiding a particular region lowers the model's confidence in its prediction, that region may have influenced the result. If hiding a region makes little difference, it may have contributed less.

The maps did not always highlight the same regions across the four models. Some MONET maps were completely flat, for example for the nevus in the gallery: hiding any tested square did not lower MONET's top-class probability at all.

There is an important limitation when interpreting the BiomedCLIP and MONET maps: the occlusion analysis used center-cropped images, while the committed predictions for those models were made using the full images. The maps may therefore explain a different prediction from the one reported in our main results.

### Nearest neighbors: finding similar examples

Finally, we looked for training images that were closest to an uncertain image in the models' image-feature spaces. These nearest neighbors provide examples of images the model represents similarly.

They are useful for exploring patterns and possible sources of confusion, but similarity does not mean that two lesions have the same diagnosis. A model can find visually similar images that belong to different categories.

## Why we dropped text explanations

An early version of the project explored whether vision-language models could identify concepts such as hair, rulers, or pigment networks in skin images.

The initial experiment gave mixed results. Both models retrieved images with visible hair, neither produced recognizable rulers among its top results, and the pigment-network results were inconclusive.

More importantly, evaluating these explanations properly would require a carefully hand-labelled dataset describing which concepts appear in each image. We did not have the time or resources to create one reliably.

We therefore dropped text-based explanations. We kept MONET as an image encoder and focused instead on methods that examine the image itself: Grad-CAM, occlusion maps, nearest neighbors, and comparisons with lesion masks.

This change made the project more focused. It also meant we could investigate the relationship between model predictions and visible image regions without claiming that the models could reliably describe clinical concepts in words.

## What we learned—and what we did not

The experiments produced several useful findings:

- Pretraining mattered: EfficientNet performed better than the scratch CNN.
- MONET achieved the strongest overall test-set results among the four models.
- Mutual information did not consistently outperform simpler uncertainty measures.
- Visual explanations were not always consistent across models, and heatmap overlap did not establish reliable lesion localization.

There are also important limitations. HAM10000 is relatively small and imbalanced, mostly represents fair skin, and comes from two clinical sources. About half of its labels were confirmed by histopathology. Our models were trained and evaluated on dermatoscopic images, not ordinary phone photographs.

The predicted probabilities are not calibrated clinical probabilities. We used class weights to account for the imbalance in the dataset, which can affect the meaning of those probabilities. Some CNN training runs also reached their maximum allowed number of epochs rather than stopping through early stopping.

Most importantly, **none of these models is a medical device or a substitute for a dermatologist**. Our results are limited to a research dataset and a controlled experiment. They do not establish that the models are safe or reliable for making decisions about real patients.

## How we used AI

We used AI coding assistants during the project, including Claude Code, OpenAI Codex, and ChatGPT. They helped with implementation, debugging, notebook development, and analysis.

We recorded AI use in pull requests and commit histories. The team remained responsible for research decisions, checking results, reviewing code, and deciding which conclusions the evidence supported. AI-generated suggestions were not treated as experimental evidence without verification.

## References

1. Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data. [https://doi.org/10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)
2. Tschandl, P. (2018). HAM10000_segmentations_lesion_tschandl.zip [Data set]. Harvard Dataverse. https://doi.org/10.7910/DVN/DBW86T
3. Codella, N. C. F., et al. (2018). *Skin lesion analysis toward melanoma detection: A challenge at the 2017 International Symposium on Biomedical Imaging (ISBI), hosted by the ISIC.* [https://doi.org/10.1109/ISBI.2018.8363547](https://doi.org/10.1109/ISBI.2018.8363547)
4. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking model scaling for convolutional neural networks.* Proceedings of the 36th International Conference on Machine Learning. [https://proceedings.mlr.press/v97/tan19a.html](https://proceedings.mlr.press/v97/tan19a.html)
5. Zhang, S., et al. (2024). A multimodal biomedical foundation model trained from fifteen million image-text pairs. NEJM AI. https://doi.org/10.1056/AIoa2400640
6. Kim, C., et al. (2024). *Transparent medical image AI via an image-text foundation model grounded in medical literature.* Nature Medicine. [https://doi.org/10.1038/s41591-024-02887-x](https://doi.org/10.1038/s41591-024-02887-x)
7. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* IEEE International Conference on Computer Vision. [https://doi.org/10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74)
8. Project code, notebooks, experiment records, and figures: [GitHub repository](https://github.com/dannylenney/ANN-final-project-skin-lesion-uncertainty).
