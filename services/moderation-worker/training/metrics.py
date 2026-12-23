"""
Metrics for the ViHSD classes, shared by training and evaluation.

ViHSD gives each comment one class. The model predicts two binary labels, and
the class follows from them:
    hate            -> HATE       (worker action: reject)
    toxicity only   -> OFFENSIVE  (worker action: review)
    neither         -> CLEAN      (worker action: allowed)
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

CLASS_NAMES = ['CLEAN', 'OFFENSIVE', 'HATE']
CLEAN, OFFENSIVE, HATE = range(3)
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.025), 3)


def classes_from_probs(probs: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    """Map [N, 2] probabilities (toxicity, hate) to class ids"""
    toxicity, hate = probs[:, 0] > thresholds[0], probs[:, 1] > thresholds[1]
    return np.where(hate, HATE, np.where(toxicity, OFFENSIVE, CLEAN))


def confusion(true: np.ndarray, pred: np.ndarray, num_classes: int = 3) -> np.ndarray:
    """Confusion matrix, rows are true classes and columns are predictions"""
    cells = np.asarray(true) * num_classes + np.asarray(pred)
    return np.bincount(cells, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return numerator / np.maximum(denominator, 1)


def scores_from_confusion(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class precision, recall and F1. Accepts [..., C, C] matrices"""
    hits = np.diagonal(matrix, axis1=-2, axis2=-1)
    predicted, actual = matrix.sum(axis=-2), matrix.sum(axis=-1)
    precision, recall = _safe_divide(hits, predicted), _safe_divide(hits, actual)
    return precision, recall, _safe_divide(2 * hits, predicted + actual)


def macro_f1(true: np.ndarray, pred: np.ndarray) -> float:
    return float(scores_from_confusion(confusion(true, pred))[2].mean())


def bootstrap_interval(matrix: np.ndarray, rounds: int = 2000, seed: int = 0) -> List[float]:
    """95% interval of macro F1 when the evaluated rows are resampled"""
    total = int(matrix.sum())
    draws = np.random.default_rng(seed).multinomial(total, matrix.ravel() / total, size=rounds)
    f1 = scores_from_confusion(draws.reshape(rounds, *matrix.shape))[2].mean(axis=-1)
    return [float(value) for value in np.percentile(f1, [2.5, 97.5])]


def summarize(true: np.ndarray, pred: np.ndarray, class_names: Sequence[str]) -> Dict:
    """Per-class scores, macro F1 with its interval, accuracy and confusion matrix"""
    matrix = confusion(true, pred, len(class_names))
    precision, recall, f1 = scores_from_confusion(matrix)
    per_class = {
        name: {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1': float(f1[i]),
            'support': int(matrix[i].sum()),
        }
        for i, name in enumerate(class_names)
    }
    return {
        'macro_f1': float(f1.mean()),
        'macro_f1_95ci': bootstrap_interval(matrix),
        'accuracy': float(np.trace(matrix) / matrix.sum()),
        'per_class': per_class,
        'confusion_matrix': matrix.tolist(),
    }


def tune_thresholds(true: np.ndarray, probs: np.ndarray) -> Tuple[List[float], float]:
    """Pick the (toxicity, hate) thresholds with the best macro F1. Use dev data only"""
    candidates = [(tox, hate) for tox in THRESHOLD_GRID for hate in THRESHOLD_GRID]
    scores = [macro_f1(true, classes_from_probs(probs, pair)) for pair in candidates]
    best = int(np.argmax(scores))
    return [float(value) for value in candidates[best]], float(scores[best])
