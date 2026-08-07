import inspect
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

import asl_recognition.provisional as provisional
from asl_recognition.improved import improved_transform


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    folder = tmp_path / "data/raw/asl_alphabet_test/asl_alphabet_test"
    folder.mkdir(parents=True)
    for index, label in enumerate(provisional.PROVISIONAL_LABELS):
        Image.new("RGB", (200, 200), (index * 30, 80, 140)).save(folder / f"{label}_test.jpg")
    standard = tmp_path / "standard.csv"
    pd.DataFrame([{"path": str(tmp_path / "elsewhere.jpg"), "file_sha256": "not-a-match"}]).to_csv(standard, index=False)
    return tmp_path / "data/raw", standard


def test_selection_is_deterministic_unique_and_valid(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.setattr(provisional, "ROOT", tmp_path)  # type: ignore[attr-defined]
    root, standard = _fixture(tmp_path)
    first = provisional.select_provisional_samples(root, standard)
    second = provisional.select_provisional_samples(root, standard)
    pd.testing.assert_frame_equal(first, second)
    assert first["true_label"].tolist() == ["A", "C", "L", "V", "Y"]
    assert first["true_label"].is_unique and first["provisional"].all()
    assert all((tmp_path / path).is_file() for path in first["relative_path"])


def test_selection_falls_back_deterministically_when_official_set_overlaps(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.setattr(provisional, "ROOT", tmp_path)  # type: ignore[attr-defined]
    root, standard = _fixture(tmp_path)
    selected = provisional.select_provisional_samples(root, standard)
    for index, label in enumerate(provisional.PROVISIONAL_LABELS, start=2):
        folder = root / "asl_alphabet_train/asl_alphabet_train" / label
        folder.mkdir(parents=True)
        Image.new("RGB", (200, 200), (index * 20, 40, 90)).save(folder / f"{label}{index}.jpg")
    pd.DataFrame([{"path": "unrelated", "file_sha256": selected.iloc[0]["sha256"]}]).to_csv(standard, index=False)
    fallback = provisional.select_provisional_samples(root, standard)
    assert fallback["selection_rule"].eq(provisional.FALLBACK_RULE).all()
    assert not set(fallback["sha256"]) & set(pd.read_csv(standard)["file_sha256"])


class _DeterministicModel(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = torch.arange(29, dtype=images.dtype).repeat(len(images), 1)
        return logits


def test_frozen_preprocessing_and_inference_are_deterministic(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.setattr(provisional, "ROOT", tmp_path)  # type: ignore[attr-defined]
    root, standard = _fixture(tmp_path)
    manifest = provisional.select_provisional_samples(root, standard)
    image = Image.open(tmp_path / manifest.iloc[0]["relative_path"])
    expected = improved_transform(128, False)(image)
    actual = improved_transform(128, False)(image)
    assert torch.equal(expected, actual) and tuple(actual.shape) == (3, 128, 128)
    first = provisional.infer_samples(_DeterministicModel(), manifest, 128)
    second = provisional.infer_samples(_DeterministicModel(), manifest, 128)
    columns = [column for column in first.columns if column != "inference_ms"]
    pd.testing.assert_frame_equal(first[columns], second[columns])


def test_provisional_module_contains_no_training_call() -> None:
    source = inspect.getsource(provisional)
    assert "optimizer" not in source.lower()
    assert ".backward(" not in source
    assert "training_or_selection_performed\": False" in source


def test_source_verification_supports_absent_raw_dataset(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.setattr(provisional, "ROOT", tmp_path)  # type: ignore[attr-defined]
    manifest = pd.DataFrame([{"relative_path": "data/raw/A/A2.jpg", "sha256": "a" * 64}])
    standard = pd.DataFrame([{"file_sha256": "b" * 64}])

    provisional._verify_source_files(manifest, standard)


def test_source_verification_rejects_partial_raw_dataset(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.setattr(provisional, "ROOT", tmp_path)  # type: ignore[attr-defined]
    present = tmp_path / "data/raw/A/A2.jpg"
    present.parent.mkdir(parents=True)
    present.write_bytes(b"source")
    manifest = pd.DataFrame(
        [
            {"relative_path": "data/raw/A/A2.jpg", "sha256": provisional._sha256(present)},
            {"relative_path": "data/raw/C/C2.jpg", "sha256": "a" * 64},
        ]
    )
    standard = pd.DataFrame([{"file_sha256": "b" * 64}])

    with pytest.raises(FileNotFoundError, match="incomplete"):
        provisional._verify_source_files(manifest, standard)


def test_provisional_marks_are_present() -> None:
    notebook = (provisional.ROOT / "notebooks/exploration.ipynb").read_text(encoding="utf-8")
    report = (provisional.ROOT / "reports/lab3-report.qmd").read_text(encoding="utf-8")
    assert "Ensayo provisional de inferencia" in notebook
    assert provisional.WARNING_ES in notebook
    assert provisional.WARNING_ES in report
    assert "Ensayo provisional — no sustituye fotografías propias" in inspect.getsource(provisional._plot)
