import numpy as np
import pytest

from src.doubt import mutual_information, softmax_doubt
from src.evaluate import error_detection_auroc, referral_curve


def test_information_known_answers():
    members = [[[0.5, 0.5], [1, 0]], [[0.5, 0.5], [0, 1]]]
    np.testing.assert_allclose(mutual_information(members), [0, np.log(2)])
    with pytest.raises(ValueError):
        mutual_information([[1, 0]])
    with pytest.raises(ValueError):
        softmax_doubt([[0.7, 0.7]])


def test_auc_by_counting_pairs():
    # One win and one tie against the two correct predictions.
    assert error_detection_auroc([0, 1, 1], [False, False, True]) == 0.75
    assert np.isnan(error_detection_auroc([0, 1], [True, True]))


def test_referral_uses_macro_recall():
    curve = referral_curve([1, 0, 0, 0], ["a", "a", "a", "b"], [1, 0, 0, 0], [0, .25])
    np.testing.assert_allclose(curve.ranked, [5/6, 1])
    # A random referral can remove the only member of class b.
    assert np.isnan(curve.random.iloc[1])


def test_four_models_align_rows_before_disagreement(tmp_path, monkeypatch):
    import pandas as pd
    from src import evaluate as ev

    ids = ["first", "second"]
    split = pd.DataFrame({"image_id": ids, "split": ["val", "val"]})
    monkeypatch.setattr(ev, "load_split", lambda: split)
    for i, name in enumerate(ev.MODELS):
        # Members split evenly on the first image, and all agree on the second.
        probs = np.eye(len(ev.CLASSES))[[int(i >= 2), 0]]
        frame = pd.DataFrame(probs, columns=ev.PROB_COLUMNS)
        frame["image_id"] = ids
        frame["label"] = ev.CLASSES[0]
        for seed in range(3):
            frame.iloc[::-1 if seed == 1 else 1].to_csv(tmp_path / f"{name}_seed{seed}_val.csv", index=False)
    table, _ = ev.evaluate(tmp_path, ev.MODELS)
    overall = table.query('group == "overall" and measure == "model_MI"').set_index("model")
    assert overall.loc[ev.MODELS[2], "auroc"] == 1
    assert np.isnan(overall.loc[ev.MODELS[0], "auroc"])
