"""Evaluate doubt on validation predictions. Run with python -m src.evaluate."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data import CLASSES, REPO_ROOT, load_split
from src.doubt import (cross_model_disagreement, ensemble_entropy, mutual_information,
                       seed_disagreement, softmax_doubt)

MODELS = ("scratch_cnn", "imagenet_cnn", "biomedclip", "monet")
PROB_COLUMNS = [f"p_{c}" for c in CLASSES]
FIGURES_DIR = REPO_ROOT / "figures"


def error_detection_auroc(doubt, is_wrong):
    """AUROC with mistakes as positives. Undefined for a single outcome."""
    return roc_auc_score(is_wrong, doubt) if np.unique(is_wrong).size == 2 else np.nan


def referral_curve(doubt, labels, wrong, fractions, shuffles=200, seed=0):
    """Retained macro recall vs random referral. Undefined if a class disappears."""
    doubt, wrong = np.asarray(doubt), np.asarray(wrong, dtype=bool)
    _, classes = np.unique(labels, return_inverse=True)
    n = len(classes)
    counts = np.bincount(classes)
    fractions = np.asarray(fractions)
    if np.any((fractions < 0) | (fractions >= 1)) or shuffles < 1:
        raise ValueError("Use referral fractions in [0, 1) and at least one shuffle")
    k = (fractions * n).astype(int)

    def retained(order):
        # Cumulative counts let all referral fractions use the same ordering.
        correct = []
        for c, total in enumerate(counts):
            member = classes[order] == c
            hit = member & ~wrong[order]
            remaining = total - np.r_[0, member.cumsum()][k]
            hits = hit.sum() - np.r_[0, hit.cumsum()][k]
            correct.append(np.divide(hits, remaining, out=np.full(len(k), np.nan), where=remaining > 0))
        return np.mean(correct, axis=0)

    rng = np.random.default_rng(seed)
    tie_order = rng.permutation(n)
    ranked = tie_order[np.argsort(-doubt[tie_order], kind="stable")]
    random = np.mean([retained(rng.permutation(n)) for _ in range(shuffles)], axis=0)
    return pd.DataFrame({"referred_fraction": k / n, "ranked": retained(ranked), "random": random})


def load_stacks(prediction_dir, models):
    """Read <model>_seed{0,1,2}_val.csv into {model: (seeds, images, classes)}.

    Rows follow the committed validation split. Returns (stacks, labels, image_ids).
    """
    ids = load_split().query("split == 'val'").image_id
    labels = None
    stacks = {}
    for model in models:
        members = []
        for seed in range(3):
            path = prediction_dir / f"{model}_seed{seed}_val.csv"
            df = pd.read_csv(path).set_index("image_id")
            if not df.index.is_unique or set(df.index) != set(ids):
                raise ValueError(f"Validation IDs differ in {path}")
            df = df.loc[ids]
            if not df.label.isin(CLASSES).all() or (labels is not None and not df.label.equals(labels)):
                raise ValueError(f"Invalid or inconsistent labels in {path}")
            labels = df.label
            members.append(df[PROB_COLUMNS].to_numpy())
        stacks[model] = np.stack(members)
    return stacks, labels.to_numpy(), ids.to_numpy()


def evaluate(prediction_dir, models):
    stacks, labels, _ = load_stacks(prediction_dir, models)
    return evaluate_stacks(stacks, labels)


def evaluate_stacks(stacks, labels, include_curves=True):
    """Compare all doubt scores against each model's seed-zero errors."""
    cross = {}
    if set(stacks) == set(MODELS):
        means = np.stack([s.mean(axis=0) for s in stacks.values()])
        cross = {"model_MI": mutual_information(means), "model_vote": cross_model_disagreement(means)}

    rows, curves = [], []
    for model, stack in stacks.items():
        wrong = np.asarray(CLASSES)[stack[0].argmax(axis=1)] != labels
        scores = {"softmax": softmax_doubt(stack[0]), "seed_MI": mutual_information(stack),
                  "entropy": ensemble_entropy(stack), "seed_vote": seed_disagreement(stack), **cross}
        for group in ["overall", *CLASSES]:
            mask = np.ones(len(labels), bool) if group == "overall" else labels == group
            y = wrong[mask]
            for name, score in scores.items():
                auc = error_detection_auroc(score[mask], y)
                rows.append(dict(model=model, group=group, measure=name, n=len(y), errors=y.sum(), auroc=auc))
                if include_curves and len(y):
                    curve = referral_curve(score[mask], labels[mask], y, np.arange(6) / 10)
                    curves.append(curve.assign(model=model, group=group, measure=name))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()


def save_results(table, curves, folder, figure_dir=FIGURES_DIR):
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "auroc_per_class.csv", index=False, na_rep="undefined")
    curves.to_csv(folder / "referral_curves.csv", index=False, na_rep="undefined")
    figures = figure_dir
    figures.mkdir(parents=True, exist_ok=True)
    models = table.model.unique()
    for metric in ("auroc_per_class", "referral_curves"):
        fig, axes = plt.subplots(len(models), 1, figsize=(10, 4 * len(models)), squeeze=False,
                                 layout="constrained")
        for model, ax in zip(models, axes[:, 0]):
            if metric == "auroc_per_class":
                data = table[(table.model == model) & (table.group != "overall")]
                data.pivot(index="group", columns="measure", values="auroc").plot.bar(ax=ax)
                ax.set(xlabel="True class", ylabel="Error detection AUROC", ylim=(0, 1))
            else:
                data = curves[(curves.model == model) & (curves.group == "overall")]
                data.pivot(index="referred_fraction", columns="measure", values="ranked").plot(ax=ax)
                baseline = data[data.measure == "softmax"]
                ax.plot(baseline.referred_fraction, baseline.random, "k--", label="random")
                ax.legend()
                ax.set(xlabel="Fraction referred", ylabel="Retained balanced accuracy", ylim=(0, 1))
            ax.set_title(model)
        fig.savefig(figures / f"{metric}.png")
        plt.close(fig)


if __name__ == "__main__":
    root = REPO_ROOT / "results"
    table, curves = evaluate(root / "predictions", MODELS)
    save_results(table, curves, root)
