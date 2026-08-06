import pandas as pd
import pytest
import torch

from asl_recognition.constants import CLASSES
from asl_recognition.data import (
    ASLDataset,
    assign_blocked_splits,
    compute_train_stats,
    make_transform,
    validate_no_overlap,
)


def test_expected_classes() -> None:
    assert len(CLASSES) == 29 and CLASSES[:2] == ("A", "B") and CLASSES[-3:] == ("DELETE", "NOTHING", "SPACE")


def test_split_and_dataset(tiny_manifest: pd.DataFrame) -> None:
    split = assign_blocked_splits(tiny_manifest, (0.5, 0.25, 0.25), 19644)
    validate_no_overlap(split)
    assert set(split["split"]) == {"train", "validation", "test"}
    dataset = ASLDataset(split.iloc[:2], make_transform(64, [0.5] * 3, [0.2] * 3))
    image, label = dataset[0]
    assert image.shape == (3, 64, 64) and isinstance(label, int)


def test_train_only_stats(tiny_manifest: pd.DataFrame) -> None:
    frame = tiny_manifest.iloc[:2].assign(split="train")
    mean, std = compute_train_stats(frame, 16)
    assert len(mean) == len(std) == 3
    with pytest.raises(ValueError): compute_train_stats(frame.assign(split="test"), 16)


def test_transform_augmentation(tiny_manifest: pd.DataFrame) -> None:
    dataset = ASLDataset(tiny_manifest.iloc[:1], make_transform(64, [0.5] * 3, [0.2] * 3, True))
    assert isinstance(dataset[0][0], torch.Tensor)

