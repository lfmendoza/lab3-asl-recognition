import inspect
import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from asl_recognition.constants import ROOT
from asl_recognition.improved import IMAGENET_MEAN, IMAGENET_STD, BestCheckpoint
from asl_recognition.robust import (
    _train,
    bootstrap_intervals,
    build_robust_model,
    discriminative_parameter_groups,
    evaluate_predictions,
    freeze_robust_backbone,
    load_robust_config,
    partial_unfreeze_robust,
    robust_split_for_index,
    robust_transform,
    validate_audit_freeze,
    validate_robust_manifest,
)


def test_grouped_manifest_contract_and_balance() -> None:
    frame = pd.read_csv(ROOT / "artifacts/manifests/robust-v3.csv")
    validate_robust_manifest(frame)
    assert not frame["relative_path"].duplicated().any()
    assert not frame["file_sha256"].duplicated().any()
    assert (frame.groupby("group_id")["split"].nunique() == 1).all()
    counts = frame.groupby(["split", "class"]).size().unstack()
    assert (counts.max(axis=1) - counts.min(axis=1) <= 1).all()


def test_window_assignment_is_deterministic_and_buffered() -> None:
    config = load_robust_config(ROOT / "configs/robust-v3.yaml")
    assert robust_split_for_index(1, config) == robust_split_for_index(100, config) == "train"
    assert robust_split_for_index(501, config) == "validation"
    assert robust_split_for_index(1701, config) == "audit"
    assert robust_split_for_index(401, config) is None
    assert set(config.train_windows).isdisjoint(config.validation_windows)
    assert set(config.train_windows).isdisjoint(config.audit_windows)


def test_train_and_evaluation_transforms_are_separate() -> None:
    image = Image.new("RGB", (200, 200), (70, 100, 130))
    evaluation = robust_transform(224, False)
    first = evaluation(image); second = evaluation(image)
    assert torch.equal(first, second) and tuple(first.shape) == (3, 224, 224)
    train_repr = repr(robust_transform(224, True))
    eval_repr = repr(evaluation)
    assert "RandomResizedCrop" in train_repr and "RandomErasing" in train_repr
    assert "Random" not in eval_repr and "Normalize" in eval_repr
    assert "HorizontalFlip" not in train_repr and "VerticalFlip" not in train_repr


def test_weights_output_freezing_and_discriminative_lrs() -> None:
    model = build_robust_model("mobilenet_v3_small", pretrained=False)
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 29)
    freeze_robust_backbone(model, "mobilenet_v3_small")
    frozen = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    partial_unfreeze_robust(model, "mobilenet_v3_small", 3)
    partial = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    groups = discriminative_parameter_groups(model, "mobilenet_v3_small", 1e-4, 3e-4)
    assert partial > frozen and [group["lr"] for group in groups] == [1e-4, 3e-4]
    assert IMAGENET_MEAN == [0.485, 0.456, 0.406] and IMAGENET_STD == [0.229, 0.224, 0.225]


def test_best_macro_f1_checkpoint_restores() -> None:
    model = torch.nn.Linear(2, 2); best = BestCheckpoint()
    best.consider(model, 0.5, 0.5, 1)
    expected = model.weight.detach().clone()
    with torch.no_grad(): model.weight.add_(3)
    best.consider(model, 0.4, 0.9, 2); best.restore(model)
    assert best.epoch == 1 and torch.equal(model.weight, expected)


def test_progressive_stage_compares_epoch_zero_checkpoint() -> None:
    source = inspect.getsource(_train)
    assert 'best.consider(model, initial_metrics["macro_f1"]' in source
    assert '"epoch": 0' in source


def test_freeze_json_contains_no_nan() -> None:
    path = ROOT / "artifacts/metrics/robust-v3-freeze.json"
    if path.exists():
        json.loads(path.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def test_audit_freeze_and_second_access_guards() -> None:
    freeze = {"status": "frozen_before_audit", "audit_access_count": 0, "manifest_sha256": "m", "checkpoint_sha256": "c"}
    validate_audit_freeze(freeze, "m", "c", False)
    with pytest.raises(RuntimeError): validate_audit_freeze(None, "m", "c", False)
    with pytest.raises(RuntimeError): validate_audit_freeze(freeze, "m", "c", True)
    with pytest.raises(RuntimeError): validate_audit_freeze(freeze, "wrong", "c", False)


def test_bootstrap_intervals_are_deterministic() -> None:
    truth = np.arange(29); probabilities = np.eye(29)
    first = bootstrap_intervals(truth, probabilities, 19644, samples=50)
    second = bootstrap_intervals(truth, probabilities, 19644, samples=50)
    assert first == second == {"accuracy_95": [1.0, 1.0], "macro_f1_95": [1.0, 1.0]}


def test_evaluation_source_uses_eval_and_inference_mode() -> None:
    source = inspect.getsource(evaluate_predictions)
    assert "model.eval()" in source and "torch.inference_mode()" in source
