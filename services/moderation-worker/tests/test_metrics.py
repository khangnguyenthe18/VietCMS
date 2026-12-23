import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from training.metrics import (
    CLASS_NAMES, CLEAN, HATE, OFFENSIVE, classes_from_probs, macro_f1, summarize, tune_thresholds
)


def test_hate_wins_over_toxicity():
    probs = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])
    assert classes_from_probs(probs, [0.5, 0.5]).tolist() == [CLEAN, OFFENSIVE, HATE, HATE]


def test_scores_match_sklearn():
    rng = np.random.default_rng(1)
    true, pred = rng.integers(0, 3, 300), rng.integers(0, 3, 300)
    summary = summarize(true, pred, CLASS_NAMES)

    for metric, function in (('precision', precision_score), ('recall', recall_score), ('f1', f1_score)):
        ours = [summary['per_class'][name][metric] for name in CLASS_NAMES]
        assert ours == pytest.approx(function(true, pred, average=None))
    assert summary['macro_f1'] == pytest.approx(f1_score(true, pred, average='macro'))
    low, high = summary['macro_f1_95ci']
    assert low < summary['macro_f1'] < high


def test_class_that_is_never_predicted_scores_zero():
    summary = summarize(np.array([0, 0, 2]), np.array([0, 0, 0]), CLASS_NAMES)
    assert summary['per_class']['HATE'] == {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 1}


def test_tuning_finds_separating_thresholds():
    true = np.array([CLEAN, OFFENSIVE, HATE])
    probs = np.array([[0.2, 0.1], [0.4, 0.1], [0.4, 0.3]])
    thresholds, score = tune_thresholds(true, probs)
    assert score == 1.0
    assert macro_f1(true, classes_from_probs(probs, thresholds)) == 1.0
