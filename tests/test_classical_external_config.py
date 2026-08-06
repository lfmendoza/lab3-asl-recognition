from pathlib import Path

import numpy as np

from asl_recognition.classical import fit_linear_svm, hog_features
from asl_recognition.config import load_config
from asl_recognition.external import external_manifest, validate_external_requirements


def test_hog_and_svm() -> None:
    images = np.random.default_rng(19644).random((8, 64, 64, 3))
    features = hog_features(images)
    model = fit_linear_svm(features, np.array([0, 0, 0, 0, 1, 1, 1, 1]))
    assert features.shape[0] == 8 and len(model.predict(features)) == 8


def test_config() -> None:
    assert load_config("configs/smoke.yaml").synthetic is True


def test_external(tmp_path: Path) -> None:
    member = tmp_path / "Luis"; member.mkdir()
    for label in "ABCDE": (member / f"{label}_1.jpg").touch()
    frame = external_manifest(tmp_path)
    assert len(frame) == 5 and validate_external_requirements(frame) == []


def test_external_placeholder(tmp_path: Path) -> None:
    assert validate_external_requirements(external_manifest(tmp_path))

