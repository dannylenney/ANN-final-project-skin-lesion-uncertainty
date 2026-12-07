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


def _pair(value, name):
    """Convert an integer or (height, width) pair to two positive integers."""
    if isinstance(value, (int, np.integer)):
        pair = (int(value), int(value))
    else:
        pair = tuple(value)
    if len(pair) != 2 or any(not isinstance(x, (int, np.integer)) or x <= 0 for x in pair):
        raise ValueError(f"{name} must be a positive integer or pair of positive integers")
    return tuple(map(int, pair))


def occlusion_map(predict_fn, image, patch, stride):
    """Return a 0-1 occlusion map for the image's initially predicted class.

    A grey patch is moved across the image. Each location is scored by how much
    the initially predicted class probability drops when that patch is hidden.
    Overlapping patch scores are averaged. The result has shape (height, width).
    predict_fn must accept a batch of images and return (batch, classes) probabilities.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    if not np.isfinite(image).all():
        raise ValueError("image contains non-finite values")

    patch_h, patch_w = _pair(patch, "patch")
    stride_h, stride_w = _pair(stride, "stride")
    height, width = image.shape[:2]
    if patch_h > height or patch_w > width:
        raise ValueError("patch cannot be larger than the image")

    baseline = np.asarray(predict_fn(image[None]), dtype=np.float32)
    if baseline.ndim != 2 or baseline.shape[0] != 1 or baseline.shape[1] < 2:
        raise ValueError("predict_fn must return probabilities with shape (batch, classes)")
    if not np.isfinite(baseline).all():
        raise ValueError("predict_fn returned non-finite probabilities")

    target_class = int(np.argmax(baseline[0]))
    baseline_score = float(baseline[0, target_class])

    def positions(length, patch_length, step):
        starts = list(range(0, length - patch_length + 1, step))
        final = length - patch_length
        if starts[-1] != final:
            starts.append(final)
        return starts

    locations = [
        (y, x)
        for y in positions(height, patch_h, stride_h)
        for x in positions(width, patch_w, stride_w)
    ]

    masked_images = np.repeat(image[None], len(locations), axis=0)
    for i, (y, x) in enumerate(locations):
        masked_images[i, y:y + patch_h, x:x + patch_w] = 0.5

    masked_probs = np.asarray(predict_fn(masked_images), dtype=np.float32)
    if masked_probs.shape != (len(locations), baseline.shape[1]):
        raise ValueError("predict_fn returned an unexpected probability shape")
    if not np.isfinite(masked_probs).all():
        raise ValueError("predict_fn returned non-finite probabilities")

    score_drops = np.maximum(0, baseline_score - masked_probs[:, target_class])
    heatmap = np.zeros((height, width), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)

    for (y, x), drop in zip(locations, score_drops):
        heatmap[y:y + patch_h, x:x + patch_w] += drop
        counts[y:y + patch_h, x:x + patch_w] += 1

    heatmap = np.divide(heatmap, counts, out=np.zeros_like(heatmap), where=counts > 0)
    peak = float(heatmap.max())
    if peak > 0:
        heatmap /= peak
    return heatmap


def nearest_neighbors(embeddings, query, k=5):
    """Return (indices, cosine_similarities) for the k closest training embeddings."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    query = np.asarray(query, dtype=np.float32)

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("embeddings must be a non-empty 2D array")
    if query.ndim != 1 or query.shape[0] != embeddings.shape[1]:
        raise ValueError("query must be a 1D vector matching the embedding width")
    if not np.isfinite(embeddings).all() or not np.isfinite(query).all():
        raise ValueError("embeddings and query must contain only finite values")
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(embeddings):
        raise ValueError("k must be between 1 and the number of embeddings")

    norms = np.linalg.norm(embeddings, axis=1)
    query_norm = np.linalg.norm(query)
    denominator = norms * query_norm
    similarities = np.divide(
        embeddings @ query,
        denominator,
        out=np.zeros(len(embeddings), dtype=np.float32),
        where=denominator > 0,
    )
    indices = np.argsort(-similarities, kind="stable")[:k]
    return indices, similarities[indices]
