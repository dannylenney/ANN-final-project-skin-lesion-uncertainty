# H3 on validation

Grad-CAM gives **mixed** evidence. For the scratch CNN, correct/confident predictions had more heat inside the lesion than wrong or unsure predictions (70.8%, 58.3%, 54.2%). For EfficientNet the direction reversed (40.1%, 50.6%, 46.9%). The mask covers more of the image in some groups, so raw overlap also reflects lesion size. The [group table](heatmap_in_lesion.csv) gives the mean lesion area and the counts used for each mean.

These are seed-0 predictions on 2,004 validation images. Confidence is the maximum predicted class probability. “Correct + confident” selects correct predictions at or above the model’s 80th percentile of confidence. “Unsure” selects predictions at or below its 20th percentile. Thresholds use the full validation cohort. All errors are in “wrong,” including those that also qualify as unsure.

Each image contributes one heatmap-mass fraction. Masks use the image loader’s center crop followed by nearest-neighbor resizing to 224 square pixels. Grad-CAM maps use the same bilinear upsampling as the example overlays. Zero-mass maps have undefined fractions and are excluded from the mean; the table records the number defined.

## Reproduce

Run `python -m src.lesion_overlap MASK_ZIP GRADCAM_DIR` with [Philipp Tschandl’s HAM10000 masks](https://doi.org/10.7910/DVN/DBW86T) (CC BY-NC 4.0, archive `HAM10000_segmentations_lesion_tschandl.zip`) and the [seed-0 Grad-CAM directory](https://drive.google.com/drive/folders/1b9PvVGX3KuvhddJ1iOZAawLU01nSZ3F5).

For occlusion, add `--occlusion-run OCCLUSION_DIR --occlusion-predictions PREDICTIONS_DIR` once the generating checkpoints and center crop are verified. The runner reads the completed validation IDs in status.json, the corresponding 224×224 arrays under maps/<model>/, and each generating model’s full seed-0 validation CSV. PR #48 currently contains only the setup and split checks, so the provenance of the saved occlusion maps remains unresolved. The reported numbers cover Grad-CAM only.
