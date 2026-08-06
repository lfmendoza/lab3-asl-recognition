from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support


def classification_metrics(y_true: list[int] | np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    truth = np.asarray(y_true); predicted = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(truth, predicted, average=None, zero_division=0)
    macro = precision_recall_fscore_support(truth, predicted, average="macro", zero_division=0)
    k = min(3, probabilities.shape[1]); top = np.argpartition(probabilities, -k, axis=1)[:, -k:]
    return {"accuracy": float(accuracy_score(truth, predicted)), "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)), "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]), "top3_accuracy": float(np.mean([label in choices for label, choices in zip(truth, top, strict=True)])), "per_class": {str(i): {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])} for i in range(len(support))}}

