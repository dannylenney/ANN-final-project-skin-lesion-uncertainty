"""Image-only explanations for the CNNs: Grad-CAM heatmaps (#18)."""

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.data import CLASSES


def last_conv_layer(model):
    """Name of the model's last Conv2D layer ("top_conv" for EfficientNetB0)."""
    convs = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)]
    if not convs:
        raise ValueError("The model has no Conv2D layer")
    return convs[-1].name


def grad_cam(model, images, layer_name, class_index=None):
    """Grad-CAM heatmaps, one per image, at the resolution of layer_name's output.

    class_index: None for each image's predicted class, an int for one class for all
    images, or one index per image. Gradients come from the class score before the
    softmax (the logit), as in the Grad-CAM paper, so confident predictions don't give
    vanishing gradients. Each heatmap is ReLU'd and scaled to 0-1 (an all-zero map
    stays zero). Expects a model whose last layer is a Dense softmax layer.
    """
    head = model.layers[-1]
    if not (isinstance(head, tf.keras.layers.Dense) and head.activation.__name__ == "softmax"):
        raise ValueError("grad_cam expects a model ending in a Dense softmax layer")
    grad_model = tf.keras.Model(model.input, [model.get_layer(layer_name).output, head.input])
    images = tf.convert_to_tensor(images, dtype=tf.float32)
    with tf.GradientTape() as tape:
        feature_maps, features = grad_model(images, training=False)
        logits = tf.matmul(features, head.kernel) + head.bias
        if class_index is None:
            classes = tf.argmax(logits, axis=1, output_type=tf.int32)
        else:
            classes = tf.broadcast_to(tf.constant(class_index, dtype=tf.int32), [tf.shape(logits)[0]])
        scores = tf.gather(logits, classes[:, None], batch_dims=1)
    grads = tape.gradient(scores, feature_maps)
    channel_weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.einsum("nhwc,nc->nhw", feature_maps, channel_weights)).numpy()
    peak = cam.max(axis=(1, 2), keepdims=True)
    return np.divide(cam, peak, out=np.zeros_like(cam), where=peak > 0)


def grad_cam_batches(model, dataset, layer_name):
    """grad_cam for every batch of a (images, labels) dataset, stacked in dataset order."""
    return np.concatenate([grad_cam(model, images, layer_name) for images, _ in dataset])


def upsample_heatmap(heatmap, size=224):
    """Resize one heatmap (h, w) or a stack (n, h, w) to size x size (bilinear, kept in 0-1)."""
    heatmap = np.asarray(heatmap, dtype=np.float32)
    stack = heatmap[None] if heatmap.ndim == 2 else heatmap
    resized = tf.image.resize(stack[..., None], [size, size], method="bilinear").numpy()[..., 0]
    resized = np.clip(resized, 0, 1)
    return resized[0] if heatmap.ndim == 2 else resized


def pick_examples(labels, preds_a, preds_b, n=6, seed=0):
    """Pick about n validation rows for a figure: melanomas and other classes, right and wrong.

    Categories (in this order): melanoma both models right, melanoma at least one wrong,
    other class both right, other class at least one wrong. Returns row indices.
    """
    labels, preds_a, preds_b = map(np.asarray, (labels, preds_a, preds_b))
    both_right = (preds_a == labels) & (preds_b == labels)
    melanoma = labels == "mel"
    groups = [melanoma & both_right, melanoma & ~both_right, ~melanoma & both_right, ~melanoma & ~both_right]
    per_group = [n // 6, n // 6, n // 3, n - 2 * (n // 6) - n // 3]
    rng = np.random.default_rng(seed)
    picked = []
    for mask, k in zip(groups, per_group):
        rows = np.flatnonzero(mask)
        picked.extend(rng.choice(rows, size=min(k, len(rows)), replace=False).tolist())
    return picked


def plot_grad_cam_examples(images, true_labels, model_outputs, path):
    """One row per image: the image, then each model's Grad-CAM overlaid on it.

    model_outputs maps a display name to (heatmaps, probs) for the same rows as images
    (heatmaps at conv resolution, probs with one column per class in CLASSES order).
    """
    n_rows, n_cols = len(images), 1 + len(model_outputs)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows), squeeze=False,
                             layout="constrained")  # keeps the suptitle clear of the first row
    for row, (image, label) in enumerate(zip(images, true_labels)):
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"Image (true: {label})", fontsize=10)
        for col, (name, (heatmaps, probs)) in enumerate(model_outputs.items(), start=1):
            predicted = CLASSES[int(np.argmax(probs[row]))]
            axes[row, col].imshow(image)
            axes[row, col].imshow(upsample_heatmap(heatmaps[row], size=image.shape[0]), cmap="jet", alpha=0.4, vmin=0, vmax=1)
            axes[row, col].set_title(f"{name}: {predicted} ({np.max(probs[row]):.2f})", fontsize=10,
                                     color="green" if predicted == label else "red")
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Grad-CAM: where each CNN looked (red = most important). Green title = right, red = wrong.")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def share_inside_mask(heatmap, mask):
    """Fraction of nonnegative heatmap mass inside an aligned binary lesion mask."""
    heatmap = np.asarray(heatmap, dtype=float)
    mask = np.asarray(mask)
    if heatmap.ndim != 2 or heatmap.shape != mask.shape or heatmap.size == 0:
        raise ValueError("Expected matching, nonempty 2D arrays")
    if not np.isfinite(heatmap).all() or (heatmap < 0).any():
        raise ValueError("Expected finite nonnegative heat")
    if not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a binary mask")
    total = heatmap.sum()
    return heatmap[mask.astype(bool)].sum() / total if total else np.nan
