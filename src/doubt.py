"""Per-image doubt scores. Members must use the same image and class order."""

import numpy as np


def _probabilities(probs, ndim):
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != ndim or 0 in probs.shape or probs.shape[-1] < 2:
        raise ValueError(f"Expected a non-empty {ndim}D probability array with at least two classes")
    if (not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any()
            or not np.allclose(probs.sum(axis=-1), 1, atol=1e-6, rtol=0)):
        raise ValueError("Invalid class probabilities")
    return probs


def _entropy(probs):
    logs = np.log(probs, where=probs > 0, out=np.zeros_like(probs))
    return -(probs * logs).sum(axis=-1)


def mutual_information(probs):
    """Entropy of the member mean minus mean member entropy, in nats per image."""
    probs = _probabilities(probs, 3)
    return np.maximum(0, _entropy(probs.mean(axis=0)) - _entropy(probs).mean(axis=0))


def softmax_doubt(probs):
    """Return one minus the top probability for each row of (images, classes)."""
    return 1 - np.max(_probabilities(probs, 2), axis=1)


def ensemble_entropy(probs):
    """Return entropy in nats after averaging (seeds, images, classes) over seeds."""
    return _entropy(_probabilities(probs, 3).mean(axis=0))


def _vote_disagreement(probs):
    """Return the fraction outside the plurality. Each vote uses the first maximum."""
    probs = _probabilities(probs, 3)
    votes = np.argmax(probs, axis=2)
    counts = [(votes == label).sum(axis=0) for label in range(np.shape(probs)[2])]
    return 1 - np.max(counts, axis=0) / len(votes)


def seed_disagreement(probs):
    """Score disagreement across seeds given (seeds, images, classes)."""
    return _vote_disagreement(probs)


def cross_model_disagreement(probs):
    """Score (models, images, classes) with each model already averaged over seeds."""
    return _vote_disagreement(probs)
