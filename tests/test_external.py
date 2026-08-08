import inspect
import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

import asl_recognition.external as external
from asl_recognition.constants import CLASSES
from asl_recognition.robust import build_robust_model


def test_manifest_and_requirements(tmp_path: Path) -> None:
    member = tmp_path / "Luis"; member.mkdir()
    for label in "ABCDE": (member / f"{label}_1.jpg").touch()
    frame = external.external_manifest(tmp_path)
    assert len(frame) == 5 and external.validate_external_requirements(frame) == []


def test_requirements_flag_missing_or_invalid(tmp_path: Path) -> None:
    assert external.validate_external_requirements(external.external_manifest(tmp_path))
    member = tmp_path / "Luis"; member.mkdir()
    (member / "not-a-sign.jpg").touch()
    for label in "AB": (member / f"{label}_1.jpg").touch()
    issues = external.validate_external_requirements(external.external_manifest(tmp_path))
    assert any("do not match" in issue for issue in issues)
    assert any("fewer than five" in issue for issue in issues)


def _write_checkpoint(path: Path) -> str:
    model = build_robust_model("mobilenet_v3_small", pretrained=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict()}, path)
    return external._sha256(path)


def _freeze_payload(digest: str) -> dict:
    return {
        "status": "frozen_before_audit",
        "checkpoint": "artifacts/runs/robust-v3/F_refined_winner.pt",
        "checkpoint_sha256": digest,
        "configuration": {"winner": {"architecture": "mobilenet_v3_small"}},
    }


def test_load_frozen_robust_model_verifies_checkpoint_hash(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.setattr(external, "ROOT", tmp_path)  # type: ignore[attr-defined]
    checkpoint = tmp_path / "artifacts/runs/robust-v3/F_refined_winner.pt"
    digest = _write_checkpoint(checkpoint)
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(_freeze_payload(digest)))
    model, loaded = external.load_frozen_robust_model(freeze_path)
    assert loaded["checkpoint_sha256"] == digest
    assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 29)


def test_load_frozen_robust_model_rejects_tampered_checkpoint(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.setattr(external, "ROOT", tmp_path)  # type: ignore[attr-defined]
    checkpoint = tmp_path / "artifacts/runs/robust-v3/F_refined_winner.pt"
    _write_checkpoint(checkpoint)
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(_freeze_payload("0" * 64)))
    with pytest.raises(RuntimeError, match="SHA-256"):
        external.load_frozen_robust_model(freeze_path)


class _DeterministicModel(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.arange(29, dtype=images.dtype).repeat(len(images), 1)


def test_infer_external_is_deterministic(tmp_path: Path) -> None:
    member = tmp_path / "Luis"; member.mkdir()
    path = member / "A_1.jpg"
    Image.new("RGB", (200, 200), (10, 20, 30)).save(path)
    frame = pd.DataFrame([{"member": "Luis", "label": "A", "path": str(path), "valid_name": True}])
    model = _DeterministicModel()
    first = external.infer_external(model, frame, 224)
    second = external.infer_external(model, frame, 224)
    columns = [column for column in first.columns if column != "inference_ms"]
    pd.testing.assert_frame_equal(first[columns], second[columns])
    assert first.iloc[0]["top1"] == CLASSES[28]
    assert bool(first.iloc[0]["correct"]) is False


def test_evaluate_external_end_to_end(tmp_path: Path, monkeypatch: object) -> None:
    real_config = external.ROOT / "configs/robust-v3.yaml"
    monkeypatch.setattr(external, "ROOT", tmp_path)  # type: ignore[attr-defined]
    group_root = tmp_path / "group-signs"
    member = group_root / "Luis"; member.mkdir(parents=True)
    for label in "ABCDE":
        Image.new("RGB", (200, 200), (50, 60, 70)).save(member / f"{label}_1.jpg")

    checkpoint = tmp_path / "artifacts/runs/robust-v3/F_refined_winner.pt"
    digest = _write_checkpoint(checkpoint)
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(_freeze_payload(digest)))

    summary = external.evaluate_external(group_root, freeze_path, real_config)
    assert summary["sample_count"] == 5
    assert summary["members"] == ["Luis"]
    assert (tmp_path / "artifacts/metrics/external-predictions.csv").exists()
    assert (tmp_path / "artifacts/metrics/external-summary.json").exists()
    assert (tmp_path / "reports/figures/external-signs.png").exists()

    external.verify_external()

    with pytest.raises(FileExistsError):
        external.evaluate_external(group_root, freeze_path, real_config)


def test_evaluate_external_rejects_incomplete_photos(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.setattr(external, "ROOT", tmp_path)  # type: ignore[attr-defined]
    group_root = tmp_path / "group-signs"
    member = group_root / "Luis"; member.mkdir(parents=True)
    for label in "AB":
        Image.new("RGB", (200, 200), (50, 60, 70)).save(member / f"{label}_1.jpg")
    with pytest.raises(RuntimeError, match="Exercise 8"):
        external.evaluate_external(group_root, tmp_path / "freeze.json", tmp_path / "config.yaml")


def test_external_module_contains_no_training_call() -> None:
    source = inspect.getsource(external)
    assert "optimizer" not in source.lower()
    assert ".backward(" not in source
    assert '"training_or_selection_performed": False' in source
