import numpy as np
import pytest
import torch

from asl_recognition.metrics import classification_metrics
from asl_recognition.models import MLP, CompactCNN, DeepCNN


@pytest.mark.parametrize("model", [CompactCNN(), DeepCNN(), MLP(hidden=16)])
def test_forward(model: torch.nn.Module) -> None:
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 29)


def test_metrics() -> None:
    scores = np.eye(3)[[0, 1, 2, 1]]
    metrics = classification_metrics([0, 1, 2, 0], scores)
    assert 0 <= metrics["macro_f1"] <= 1 and metrics["top3_accuracy"] == 1

