"""Structural validation and frozen-model inference for group members' own ASL photographs.

Exercise 8 requires scoring real, group-member-made hand signs through the best
frozen model. This module never trains, tunes, or selects on these photographs:
it only loads the already-audited robust-v3 checkpoint and reports predictions.
"""

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image

from .constants import CLASSES, ROOT
from .robust import build_robust_model, load_robust_config, robust_transform

PATTERN = re.compile(r"^(?P<label>[A-Za-z]|DELETE|NOTHING|SPACE)_(?P<number>\d+)\.(?:jpe?g|png)$", re.IGNORECASE)


def external_manifest(root: Path) -> pd.DataFrame:
    rows = []
    if not root.exists(): return pd.DataFrame(columns=["member", "label", "path", "valid_name"])
    for path in sorted(root.glob("*/*")):
        if not path.is_file(): continue
        match = PATTERN.match(path.name); label = match.group("label").upper() if match else ""
        rows.append({"member": path.parent.name, "label": label, "path": str(path.resolve()), "valid_name": bool(match and label in CLASSES)})
    return pd.DataFrame(rows)


def validate_external_requirements(frame: pd.DataFrame) -> list[str]:
    issues = []
    if frame.empty: return ["No external photographs were found"]
    if not frame["valid_name"].all(): issues.append("Some filenames do not match <LETTER>_<n>.jpg")
    for member, group in frame[frame["valid_name"]].groupby("member"):
        if group["label"].nunique() < 5: issues.append(f"{member} has fewer than five distinct letters")
    return issues


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_robust_model(freeze_path: Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load the audited robust-v3 checkpoint, verifying it matches its own freeze record."""
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "frozen_before_audit":
        raise RuntimeError("Robust-v3 freeze record is missing or invalid; run freeze-robust first")
    checkpoint = ROOT / str(freeze["checkpoint"])
    if not checkpoint.exists():
        raise FileNotFoundError(f"Frozen checkpoint is missing: {checkpoint}")
    if _sha256(checkpoint) != freeze["checkpoint_sha256"]:
        raise RuntimeError("Frozen checkpoint no longer matches its recorded SHA-256")
    architecture = str(freeze["configuration"]["winner"]["architecture"])
    model = build_robust_model(architecture, pretrained=False)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, freeze


def infer_external(model: torch.nn.Module, frame: pd.DataFrame, image_size: int) -> pd.DataFrame:
    transform = robust_transform(image_size, augment=False)
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for sample in frame.to_dict("records"):
            path = Path(str(sample["path"]))
            with Image.open(path) as image:
                tensor = transform(image.copy()).unsqueeze(0)
            started = time.perf_counter()
            probabilities = torch.softmax(model(tensor), dim=1)[0]
            elapsed_ms = (time.perf_counter() - started) * 1000
            order = torch.argsort(probabilities, descending=True)[:3].tolist()
            top3 = [{"label": CLASSES[index], "probability": float(probabilities[index])} for index in order]
            rows.append({
                "member": sample["member"],
                "true_label": sample["label"],
                "top1": top3[0]["label"],
                "top1_confidence": top3[0]["probability"],
                "correct": top3[0]["label"] == sample["label"],
                "top3": json.dumps(top3, separators=(",", ":")),
                "top3_correct": sample["label"] in {entry["label"] for entry in top3},
                "inference_ms": elapsed_ms,
            })
    return pd.DataFrame(rows)


def _plot(frame: pd.DataFrame, predictions: pd.DataFrame, destination: Path) -> None:
    merged = pd.concat([frame.reset_index(drop=True), predictions.drop(columns="member").reset_index(drop=True)], axis=1)
    members = sorted(merged["member"].unique())
    max_per_member = merged.groupby("member").size().max()
    figure, axes = plt.subplots(len(members), max_per_member, figsize=(2.6 * max_per_member, 2.8 * len(members)), squeeze=False)
    for row_index, member in enumerate(members):
        member_rows = merged[merged["member"] == member].reset_index(drop=True)
        for column_index in range(max_per_member):
            axis = axes[row_index][column_index]
            if column_index < len(member_rows):
                sample = member_rows.iloc[column_index]
                with Image.open(sample["path"]) as image:
                    axis.imshow(image.convert("RGB"))
                marker = "✓" if sample["correct"] else "✗"
                axis.set_title(f"{sample['true_label']} → {sample['top1']} {marker}\n{sample['top1_confidence']:.1%}", fontsize=9)
            axis.axis("off")
        axes[row_index][0].text(-0.35, 0.5, member, transform=axes[row_index][0].transAxes, ha="right", va="center", fontsize=10, fontweight="bold", rotation=90)
    figure.suptitle("Fotografías propias del grupo evaluadas con el modelo congelado robust-v3", fontsize=13, fontweight="bold")
    figure.tight_layout(rect=(0.03, 0, 1, 0.95))
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=170)
    plt.close(figure)


def evaluate_external(
    group_signs_root: Path = ROOT / ".local/group-signs",
    freeze_path: Path = ROOT / "artifacts/metrics/robust-v3-freeze.json",
    config_path: Path = ROOT / "configs/robust-v3.yaml",
    overwrite: bool = False,
) -> dict[str, Any]:
    predictions_path = ROOT / "artifacts/metrics/external-predictions.csv"
    summary_path = ROOT / "artifacts/metrics/external-summary.json"
    figure_path = ROOT / "reports/figures/external-signs.png"
    outputs = [predictions_path, summary_path, figure_path]
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Refusing to overwrite external evaluation artifacts: {existing}")

    frame = external_manifest(group_signs_root)
    issues = validate_external_requirements(frame)
    if issues:
        raise RuntimeError(f"Own photographs do not satisfy Exercise 8 requirements yet: {issues}")

    valid = frame[frame["valid_name"]].reset_index(drop=True)
    config = load_robust_config(config_path)
    model, freeze = load_frozen_robust_model(freeze_path)
    predictions = infer_external(model, valid, config.image_size)

    per_member = predictions.groupby("member").agg(
        photos=("correct", "size"), correct=("correct", "sum"), top3_correct=("top3_correct", "sum"),
        mean_confidence=("top1_confidence", "mean"),
    )
    per_member["accuracy"] = per_member["correct"] / per_member["photos"]
    per_member["top3_accuracy"] = per_member["top3_correct"] / per_member["photos"]

    robust_summary_path = ROOT / "artifacts/metrics/robust-v3-summary.json"
    audit_macro_f1 = json.loads(robust_summary_path.read_text())["audit_metrics"]["macro_f1"] if robust_summary_path.exists() else None

    summary = {
        "phase": "external inference — group members' own photographs",
        "provisional": False,
        "purpose": "Exercise 8: score the best frozen model on real hand signs made by group members.",
        "model": "robust-v3 F_refined_winner (mobilenet_v3_small)",
        "checkpoint": freeze["checkpoint"],
        "checkpoint_sha256": freeze["checkpoint_sha256"],
        "reference_audit_macro_f1": audit_macro_f1,
        "preprocessing": f"EXIF transpose, RGB, Resize({config.image_size + 32}), CenterCrop({config.image_size}), tensor, ImageNet normalization; no augmentation",
        "members": sorted(valid["member"].unique().tolist()),
        "sample_count": len(predictions),
        "correct_count": int(predictions["correct"].sum()),
        "accuracy": float(predictions["correct"].mean()),
        "top3_correct_count": int(predictions["top3_correct"].sum()),
        "top3_accuracy": float(predictions["top3_correct"].mean()),
        "mean_confidence": float(predictions["top1_confidence"].mean()),
        "per_member": per_member.reset_index().to_dict("records"),
        "training_or_selection_performed": False,
        "limitations": "A handful of photographs per member cannot estimate population-level generalization; results describe this specific sample only and must not be used to retune the model.",
    }
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot(valid, predictions, figure_path)
    print(json.dumps(summary, indent=2))
    return summary


def verify_external() -> None:
    predictions_path = ROOT / "artifacts/metrics/external-predictions.csv"
    summary_path = ROOT / "artifacts/metrics/external-summary.json"
    figure_path = ROOT / "reports/figures/external-signs.png"
    required = [predictions_path, summary_path, figure_path]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing external evaluation artifacts: {missing}")
    predictions = pd.read_csv(predictions_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(predictions) == summary["sample_count"] and summary["training_or_selection_performed"] is False
    assert predictions["member"].nunique() == len(summary["members"])
    print("External evaluation artifacts are valid: real group-member photographs scored once with the frozen model.")
