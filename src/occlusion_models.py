"""Prediction functions for occlusion maps: image batch in, class probabilities out (#37).

The code is Ofri's from notebooks/06_occlusion_maps.ipynb, moved here so the gallery
notebook (#20) can use the same functions. Images are 0-1 floats of shape (n, 224, 224, 3),
as returned by load_image(...) / 255.

Caveat: BiomedCLIP and MONET get the 224x224 center-cropped image here, while the
committed embeddings were extracted from the full original images. Their occlusion maps
therefore explain the prediction on the cropped image, which can differ from the
committed prediction.
"""

import numpy as np
from PIL import Image


def _to_pil(images):
    """0-1 float images to 8-bit PIL images for the encoders' own preprocessing."""
    return [Image.fromarray(np.uint8(np.clip(image * 255, 0, 255))) for image in images]


def make_predictors(heads, biomedclip=None, monet=None):
    """Return {model name: predict_fn} for occlusion_map.

    heads: {"scratch_cnn", "imagenet_cnn", "biomedclip", "monet"} -> loaded Keras models
    (for the encoders, the classification head on embeddings).
    biomedclip: (preprocess, model, device) from load_biomedclip_model, without the tokenizer.
    monet: (processor, model, device) from load_monet_model.
    An encoder left as None gets no predictor.
    """

    def predict_scratch(images):
        return heads["scratch_cnn"].predict(np.asarray(images, dtype=np.float32), verbose=0)

    def predict_imagenet(images):
        return heads["imagenet_cnn"].predict(np.asarray(images, dtype=np.float32), verbose=0)

    predictors = {"scratch_cnn": predict_scratch, "imagenet_cnn": predict_imagenet}

    if biomedclip is not None:
        bio_preprocess, bio_model, bio_device = biomedclip

        def predict_biomedclip(images):
            import torch

            pixel_values = torch.stack([bio_preprocess(image) for image in _to_pil(images)]).to(bio_device)
            with torch.inference_mode():
                embeddings = bio_model.encode_image(pixel_values)
                embeddings = embeddings.float().cpu().numpy()
            return heads["biomedclip"].predict(embeddings, verbose=0)

        predictors["biomedclip"] = predict_biomedclip

    if monet is not None:
        monet_processor, monet_model, monet_device = monet

        def predict_monet(images):
            import torch

            inputs = monet_processor(images=_to_pil(images), return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(monet_device)
            with torch.inference_mode():
                embeddings = monet_model.get_image_features(pixel_values=pixel_values)
                if hasattr(embeddings, "pooler_output"):
                    embeddings = embeddings.pooler_output
                embeddings = embeddings.float().cpu().numpy()
            return heads["monet"].predict(embeddings, verbose=0)

        predictors["monet"] = predict_monet

    return predictors


def check_completed(status, selected_ids, model_names):
    """Check status.json against the fixed sample; return {model: number of completed IDs}.

    A model's completed IDs may be any subset of selected_ids (a run that stopped early
    resumes from there). Raises ValueError if an ID is outside the sample or listed twice.
    """
    selected = set(selected_ids)
    done = {}
    for model in model_names:
        completed = status["completed"].get(model, [])
        outside = sorted(set(completed) - selected)
        if outside:
            raise ValueError(f"{model}: {len(outside)} completed IDs are not in the sample, e.g. {outside[:3]}; "
                             "check OUTPUT_DIR")
        if len(completed) != len(set(completed)):
            raise ValueError(f"{model}: status.json lists an ID twice")
        done[model] = len(completed)
    return done
