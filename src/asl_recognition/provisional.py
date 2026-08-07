"""Provisional inference rehearsal on deterministic, non-standard Kaggle samples."""

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from .constants import CLASSES, ROOT
from .improved import WEIGHTS_NAME, build_mobilenet, improved_transform, load_improved_config
from .reproducibility import seed_everything

PROVISIONAL_LABELS = ("A", "C", "L", "V", "Y")
OFFICIAL_RULE = "official Kaggle asl_alphabet_test/<LABEL>_test.jpg in fixed A,C,L,V,Y order"
FALLBACK_RULE = "first numeric source image per A,C,L,V,Y outside standard by path and SHA-256; fixed order, seed 19644"
WARNING_ES = (
    "Estas imágenes pertenecen al conjunto proporcionado por Kaggle y se usan únicamente "
    "para verificar el pipeline. No sustituyen la evaluación requerida con fotografías propias."
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_source_files(manifest: pd.DataFrame, standard: pd.DataFrame) -> None:
    """Verify source bytes when the ignored raw dataset is available.

    Published artifacts must remain verifiable in CI, where ``data/raw`` is
    intentionally absent. A partially available dataset is treated as an
    error because it cannot provide trustworthy byte-level verification.
    """
    standard_hashes = set(standard["file_sha256"].astype(str))
    paths: list[Path] = []
    for row in manifest.to_dict("records"):
        relative = Path(str(row["relative_path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Provisional source path must be repository-relative: {relative}")
        digest = str(row["sha256"])
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"Invalid provisional SHA-256 for {relative}: {digest}")
        if digest in standard_hashes:
            raise ValueError(f"Provisional source overlaps the standard manifest: {relative}")
        paths.append(ROOT / relative)

    available = [path.is_file() for path in paths]
    if any(available) and not all(available):
        missing = [path.relative_to(ROOT).as_posix() for path, exists in zip(paths, available, strict=True) if not exists]
        raise FileNotFoundError(f"Provisional source dataset is incomplete: {missing}")
    if all(available):
        for path, expected in zip(paths, manifest["sha256"].astype(str), strict=True):
            if _sha256(path) != expected:
                raise ValueError(f"Provisional source hash mismatch: {path.relative_to(ROOT)}")


def locate_official_test(dataset_root: Path) -> Path:
    candidates = sorted(path for path in dataset_root.rglob("asl_alphabet_test") if path.is_dir())
    for candidate in candidates:
        if all((candidate / f"{label}_test.jpg").is_file() for label in PROVISIONAL_LABELS):
            return candidate
    raise FileNotFoundError("Official Kaggle test images A,C,L,V,Y were not found")


def select_provisional_samples(dataset_root: Path, standard_manifest: Path) -> pd.DataFrame:
    """Select before inference and reject exact path or SHA-256 overlap with standard."""
    official = locate_official_test(dataset_root)
    standard = pd.read_csv(standard_manifest)
    standard_paths = {str(Path(value).resolve()) for value in standard["path"]}
    standard_hashes = set(standard["file_sha256"].astype(str))
    official_paths = [(official / f"{label}_test.jpg").resolve() for label in PROVISIONAL_LABELS]
    official_overlap = [path for path in official_paths if str(path) in standard_paths or _sha256(path) in standard_hashes]
    use_official = not official_overlap
    rows: list[dict[str, Any]] = []
    for label in PROVISIONAL_LABELS:
        if use_official:
            path = (official / f"{label}_test.jpg").resolve()
            rule = OFFICIAL_RULE
            origin = "Kaggle grassknoted/asl-alphabet official asl_alphabet_test"
        else:
            candidates = list(dataset_root.rglob(f"{label}*.jpg"))
            candidates = [path.resolve() for path in candidates if path.parent.name == label]
            candidates.sort(key=lambda path: (int(match.group(1)) if (match := re.search(r"(\d+)$", path.stem)) else 10**12, path.as_posix()))
            eligible = [path for path in candidates if str(path) not in standard_paths and _sha256(path) not in standard_hashes]
            if not eligible:
                raise RuntimeError(f"No non-overlapping provisional sample is available for {label}")
            path = eligible[0]
            rule = FALLBACK_RULE
            origin = "Kaggle grassknoted/asl-alphabet training pool, excluded from standard manifest"
        digest = _sha256(path)
        if str(path) in standard_paths or digest in standard_hashes:
            raise RuntimeError(f"Provisional sample overlaps standard manifest: {label}")
        relative = path.relative_to(ROOT).as_posix()
        rows.append(
            {
                "sample_id": f"provisional-{label.lower()}",
                "true_label": label,
                "relative_path": relative,
                "sha256": digest,
                "origin": origin,
                "selection_rule": rule,
                "official_set_rejected_overlap_count": len(official_overlap),
                "seed": 19644,
                "provisional": True,
            }
        )
    return pd.DataFrame(rows)


def load_frozen_model(checkpoint: Path) -> nn.Module:
    model = build_mobilenet(pretrained=False)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("weights") != WEIGHTS_NAME:
        raise RuntimeError("Checkpoint weight provenance does not match improved v2")
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def infer_samples(model: nn.Module, manifest: pd.DataFrame, image_size: int) -> pd.DataFrame:
    transform = improved_transform(image_size, augment=False)
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for sample in manifest.to_dict("records"):
            path = ROOT / sample["relative_path"]
            with Image.open(path) as image:
                tensor = transform(image.copy()).unsqueeze(0)
            started = time.perf_counter()
            probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
            elapsed_ms = (time.perf_counter() - started) * 1000
            order = np.argsort(probabilities)[::-1][:3]
            top3 = [{"label": CLASSES[int(index)], "probability": float(probabilities[index])} for index in order]
            prediction = top3[0]["label"]
            rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "true_label": sample["true_label"],
                    "top1": prediction,
                    "correct": prediction == sample["true_label"],
                    "top1_confidence": top3[0]["probability"],
                    "top3": json.dumps(top3, separators=(",", ":")),
                    "top3_correct": sample["true_label"] in {entry["label"] for entry in top3},
                    "inference_ms": elapsed_ms,
                    "provisional": True,
                }
            )
    return pd.DataFrame(rows)


def _plot(manifest: pd.DataFrame, predictions: pd.DataFrame, destination: Path) -> None:
    figure, axes = plt.subplots(1, 5, figsize=(13, 3.6))
    for axis, sample, prediction in zip(axes, manifest.to_dict("records"), predictions.to_dict("records"), strict=True):
        with Image.open(ROOT / sample["relative_path"]) as image:
            axis.imshow(image.convert("RGB"))
        marker = "✓" if prediction["correct"] else "✗"
        axis.set_title(f"{sample['true_label']} → {prediction['top1']} {marker}\n{prediction['top1_confidence']:.1%}")
        axis.axis("off")
    figure.suptitle("Ensayo provisional — no sustituye fotografías propias", fontsize=14, fontweight="bold")
    figure.text(0.5, 0.02, WARNING_ES, ha="center", fontsize=8)
    figure.tight_layout(rect=(0, 0.08, 1, 0.90))
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=170)
    plt.close(figure)


def evaluate_provisional(
    dataset_root: Path,
    standard_manifest: Path,
    checkpoint: Path,
    config_path: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    manifest_path = ROOT / "artifacts/manifests/provisional-inference.csv"
    predictions_path = ROOT / "artifacts/metrics/provisional-predictions.csv"
    summary_path = ROOT / "artifacts/metrics/provisional-summary.json"
    figure_path = ROOT / "reports/figures/provisional-inference.png"
    outputs = [manifest_path, predictions_path, summary_path, figure_path]
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Refusing to overwrite provisional artifacts: {existing}")

    config = load_improved_config(config_path)
    if config.seed != 19644 or config.weights != WEIGHTS_NAME:
        raise RuntimeError("Improved v2 frozen configuration does not match expected provenance")
    seed_everything(config.seed)
    manifest = select_provisional_samples(dataset_root, standard_manifest)
    model = load_frozen_model(checkpoint)
    predictions = infer_samples(model, manifest, config.image_size)
    correct = int(predictions["correct"].sum())
    top3_correct = int(predictions["top3_correct"].sum())
    summary = {
        "phase": "provisional inference rehearsal",
        "phase_es": "ensayo provisional de inferencia",
        "provisional": True,
        "warning_es": WARNING_ES,
        "purpose": "End-to-end pipeline rehearsal; not an external generalization estimate.",
        "source": manifest["origin"].iloc[0],
        "selection_rule": manifest["selection_rule"].iloc[0],
        "official_set_rejected_overlap_count": int(manifest["official_set_rejected_overlap_count"].iloc[0]),
        "selection_seed": config.seed,
        "labels": list(PROVISIONAL_LABELS),
        "sample_count": len(predictions),
        "correct_count": correct,
        "accuracy": correct / len(predictions),
        "top3_correct_count": top3_correct,
        "top3_accuracy": top3_correct / len(predictions),
        "model": "MobileNetV3-Small standard-v2 C_partial_augmentation",
        "configuration_hash": "d4da2f867938c9e7fc53d4ecc51f7fbdde682168f828309d1c5f7c840b3f05ed",
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "preprocessing": "EXIF transpose, RGB, Resize(144), CenterCrop(128), tensor, ImageNet normalization; no augmentation",
        "standard_overlap_paths": 0,
        "standard_overlap_sha256": 0,
        "training_or_selection_performed": False,
        "limitations": "Five images from the same Kaggle dataset cannot estimate external generalization; macro F1 is not emphasized with one observation per class.",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot(manifest, predictions, figure_path)
    print(json.dumps(summary, indent=2))
    return summary


def verify_provisional(standard_manifest: Path = ROOT / "artifacts/manifests/standard.csv") -> None:
    manifest_path = ROOT / "artifacts/manifests/provisional-inference.csv"
    predictions_path = ROOT / "artifacts/metrics/provisional-predictions.csv"
    summary_path = ROOT / "artifacts/metrics/provisional-summary.json"
    figure_path = ROOT / "reports/figures/provisional-inference.png"
    required = [manifest_path, predictions_path, summary_path, figure_path]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing provisional artifacts: {missing}")
    manifest = pd.read_csv(manifest_path)
    predictions = pd.read_csv(predictions_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert manifest["sample_id"].is_unique and set(manifest["true_label"]) == set(PROVISIONAL_LABELS)
    assert len(manifest) == len(predictions) == 5 and manifest["provisional"].all()
    standard = pd.read_csv(standard_manifest)
    _verify_source_files(manifest, standard)
    assert summary["provisional"] is True and summary["training_or_selection_performed"] is False
    assert summary["phase"] == "provisional inference rehearsal"
    assert WARNING_ES in (ROOT / "reports/lab3-report.qmd").read_text(encoding="utf-8")
    assert "Ensayo provisional de inferencia" in (ROOT / "notebooks/exploration.ipynb").read_text(encoding="utf-8")
    print("Provisional inference rehearsal artifacts are valid; no training or external-evaluation claim was made.")
