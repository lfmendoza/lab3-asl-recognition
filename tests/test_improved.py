
import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from asl_recognition.constants import CLASSES
from asl_recognition.improved import (
    BestCheckpoint,
    TestAccessGuard,
    build_mobilenet,
    evaluate,
    freeze_backbone,
    improved_transform,
    parameter_counts,
    partial_unfreeze,
)


def test_split_transforms_are_distinct_and_eval_is_deterministic() -> None:
    image = Image.new("RGB", (200, 200), (80, 120, 160))
    train = improved_transform(128, True)
    validation = improved_transform(128, False)
    assert repr(train) != repr(validation)
    assert torch.equal(validation(image), validation(image))


def test_label_mapping_is_immutable() -> None:
    assert len(CLASSES) == 29
    assert {label: index for index, label in enumerate(CLASSES)}["A"] == 0
    assert {label: index for index, label in enumerate(CLASSES)}["SPACE"] == 28


def test_output_and_freezing() -> None:
    model = build_mobilenet(pretrained=False)
    assert model(torch.randn(2, 3, 128, 128)).shape == (2, 29)
    freeze_backbone(model); total, trainable_head = parameter_counts(model)
    assert 0 < trainable_head < total
    partial_unfreeze(model, 2); _, trainable_partial = parameter_counts(model)
    assert trainable_head < trainable_partial < total


def test_best_checkpoint_restores_macro_f1_winner() -> None:
    model = nn.Linear(2, 2); best = BestCheckpoint()
    with torch.no_grad(): model.weight.fill_(1)
    assert best.consider(model, 0.4, 0.5, 1)
    with torch.no_grad(): model.weight.fill_(2)
    assert not best.consider(model, 0.3, 0.9, 2)
    best.restore(model)
    assert torch.all(model.weight == 1) and best.epoch == 1


def test_test_guard_allows_exactly_one_post_freeze_access() -> None:
    guard = TestAccessGuard()
    with pytest.raises(RuntimeError): guard.authorize_test()
    guard.freeze_configuration(); guard.authorize_test()
    with pytest.raises(RuntimeError): guard.authorize_test()
    assert guard.accesses == 1


def test_evaluation_is_deterministic() -> None:
    torch.manual_seed(19644)
    model = nn.Sequential(nn.Flatten(), nn.Linear(12, 29))
    loader = DataLoader(TensorDataset(torch.ones(29, 3, 2, 2), torch.arange(29)), batch_size=8)
    first = evaluate(model, loader)[2]; second = evaluate(model, loader)[2]
    assert np.array_equal(first, second)
