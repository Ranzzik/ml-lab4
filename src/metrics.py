"""Метрики качества классификации и матрицы ошибок для всех видов задач."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, hamming_loss, precision_score, recall_score)

from .data import combo_index


def to_class(y, kind):
    y = np.asarray(y)
    return y.argmax(1) if kind == "multi_ohe" else y


def selection_score(kind, y, p):
    """Критерий выбора гиперпараметров на валидационной выборке."""
    if kind == "binary":
        return balanced_accuracy_score(y, p)
    if kind == "multilabel":
        return accuracy_score(y, p)  # доля полностью верных наборов меток
    return accuracy_score(to_class(y, kind), to_class(p, kind))


def full_metrics(kind, y, p):
    y, p = np.asarray(y), np.asarray(p)
    if kind == "binary":
        return {"accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p),
                "precision": precision_score(y, p, zero_division=0),
                "recall": recall_score(y, p, zero_division=0),
                "f1": f1_score(y, p, zero_division=0)}
    if kind == "multilabel":
        return {"accuracy": accuracy_score(y, p),
                "hamming_accuracy": 1.0 - hamming_loss(y, p),
                "f1_macro": f1_score(y, p, average="macro", zero_division=0),
                "label_accuracy": (y == p).mean(0).tolist()}
    yc, pc = to_class(y, kind), to_class(p, kind)
    return {"accuracy": accuracy_score(yc, pc),
            "f1_macro": f1_score(yc, pc, average="macro", zero_division=0)}


def confusion(kind, y, p, n_labels, combos=None):
    """Матрица ошибок: строки — истинные классы, столбцы — предсказанные."""
    if kind == "multilabel":
        yi, pi = combo_index(np.asarray(y), combos), combo_index(np.asarray(p), combos)
        cm = np.zeros((len(combos), len(combos) + 1), dtype=np.int64)
        for a, b in zip(yi, pi):
            cm[a, b] += 1
        return cm
    return confusion_matrix(to_class(y, kind), to_class(p, kind), labels=list(range(n_labels)))
