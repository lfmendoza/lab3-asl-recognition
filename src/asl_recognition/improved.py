"""Controlled MobileNetV3-Small transfer-learning experiment for standard-v2."""

import copy
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import yaml
from PIL import ImageOps
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .constants import CLASSES, ROOT
from .data import ASLDataset, manifest_digest, validate_no_overlap
from .metrics import classification_metrics
from .reproducibility import environment_metadata, seed_everything

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
WEIGHTS_NAME = "MobileNet_V3_Small_Weights.IMAGENET1K_V1"


@dataclass(frozen=True)
class ImprovedConfig:
    profile: str
    seed: int
    image_size: int
    batch_size: int
    num_workers: int
    head_epochs: int
    fine_tune_epochs: int
    early_stopping_patience: int
    head_learning_rate: float
    fine_tune_learning_rate: float
    weight_decay: float
    unfrozen_feature_blocks: int
    weights: str
    manifest_sha256: str


@dataclass
class BestCheckpoint:
    macro_f1: float = -1.0
    balanced_accuracy: float = -1.0
    epoch: int = 0
    state: dict[str, torch.Tensor] | None = None

    def consider(self, model: nn.Module, macro_f1: float, balanced_accuracy: float, epoch: int) -> bool:
        better = macro_f1 > self.macro_f1 + 1e-12
        tied = abs(macro_f1 - self.macro_f1) <= 1e-12 and balanced_accuracy > self.balanced_accuracy
        if better or tied:
            self.macro_f1 = macro_f1; self.balanced_accuracy = balanced_accuracy; self.epoch = epoch
            self.state = copy.deepcopy(model.state_dict()); return True
        return False

    def restore(self, model: nn.Module) -> None:
        if self.state is None: raise RuntimeError("No best checkpoint was recorded")
        model.load_state_dict(self.state)


class TestAccessGuard:
    """Makes accidental test access during tuning fail loudly."""

    __test__ = False

    def __init__(self) -> None: self._frozen = False; self._accesses = 0
    def freeze_configuration(self) -> None: self._frozen = True
    def authorize_test(self) -> None:
        if not self._frozen: raise RuntimeError("Test access requested before configuration freeze")
        if self._accesses: raise RuntimeError("Improved test has already been evaluated")
        self._accesses += 1
    @property
    def accesses(self) -> int: return self._accesses


def load_improved_config(path: Path) -> ImprovedConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")); return ImprovedConfig(**raw)


def improved_transform(image_size: int, augment: bool) -> transforms.Compose:
    prefix: list[Any] = [transforms.Lambda(ImageOps.exif_transpose), transforms.Lambda(lambda image: image.convert("RGB"))]
    if augment:
        spatial: list[Any] = [transforms.Resize(image_size + 16), transforms.RandomResizedCrop(image_size, scale=(0.88, 1.0), ratio=(0.95, 1.05)), transforms.RandomAffine(8, translate=(0.05, 0.05), scale=(0.95, 1.05)), transforms.ColorJitter(brightness=0.12, contrast=0.12), transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 0.8))], p=0.10)]
    else:
        spatial = [transforms.Resize(image_size + 16), transforms.CenterCrop(image_size)]
    return transforms.Compose(prefix + spatial + [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def build_mobilenet(pretrained: bool) -> nn.Module:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    final = cast(nn.Linear, model.classifier[-1]); model.classifier[-1] = nn.Linear(final.in_features, len(CLASSES))
    return cast(nn.Module, model)


def freeze_backbone(model: nn.Module) -> None:
    for parameter in model.parameters(): parameter.requires_grad = False
    mobile = cast(Any, model)
    for parameter in mobile.classifier.parameters(): parameter.requires_grad = True


def partial_unfreeze(model: nn.Module, blocks: int = 2) -> None:
    freeze_backbone(model)
    mobile = cast(Any, model)
    for block in mobile.features[-blocks:]:
        for parameter in block.parameters(): parameter.requires_grad = True


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad)


def _loader(frame: pd.DataFrame, transform: Any, config: ImprovedConfig, shuffle: bool) -> DataLoader[Any]:
    generator = torch.Generator().manual_seed(config.seed)
    return DataLoader(ASLDataset(frame, transform), batch_size=config.batch_size, shuffle=shuffle, num_workers=config.num_workers, persistent_workers=config.num_workers > 0, generator=generator)


def evaluate(model: nn.Module, loader: DataLoader[Any]) -> tuple[dict[str, Any], list[int], np.ndarray, float]:
    model.eval(); truth: list[int] = []; probabilities: list[np.ndarray] = []; started = time.perf_counter()
    with torch.inference_mode():
        for images, labels in loader:
            probabilities.append(torch.softmax(model(images), dim=1).cpu().numpy()); truth.extend(labels.tolist())
    elapsed = time.perf_counter() - started
    return classification_metrics(truth, np.concatenate(probabilities)), truth, np.concatenate(probabilities), elapsed


def _train_stage(model: nn.Module, train_frame: pd.DataFrame, validation_frame: pd.DataFrame, config: ImprovedConfig, label: str, epochs: int, learning_rate: float, augment: bool, checkpoint_path: Path) -> dict[str, Any]:
    train_loader = _loader(train_frame, improved_transform(config.image_size, augment), config, True)
    validation_loader = _loader(validation_frame, improved_transform(config.image_size, False), config, False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate, weight_decay=config.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.3, patience=1, min_lr=1e-6)
    loss_fn = nn.CrossEntropyLoss(); best = BestCheckpoint(); stale = 0; history = []; started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train(); total_loss = 0.0; correct = 0; seen = 0
        for images, labels in train_loader:
            optimizer.zero_grad(); logits = model(images); loss = loss_fn(logits, labels); loss.backward(); optimizer.step()
            total_loss += loss.detach().item() * len(labels); correct += int((logits.argmax(1) == labels).sum()); seen += len(labels)
        validation_metrics, _, _, _ = evaluate(model, validation_loader)
        macro_f1 = float(validation_metrics["macro_f1"]); balanced = float(validation_metrics["balanced_accuracy"]); scheduler.step(macro_f1)
        history.append({"epoch": epoch, "train_loss": total_loss / seen, "train_accuracy": correct / seen, "validation_accuracy": validation_metrics["accuracy"], "validation_balanced_accuracy": balanced, "validation_macro_f1": macro_f1, "learning_rate": optimizer.param_groups[0]["lr"]})
        print(f"[{label}] epoch={epoch}/{epochs} train_loss={total_loss/seen:.4f} val_f1={macro_f1:.4f} val_bal={balanced:.4f} lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)
        if best.consider(model, macro_f1, balanced, epoch): stale = 0
        else:
            stale += 1
            if stale >= config.early_stopping_patience: print(f"[{label}] early stopping at {epoch}", flush=True); break
    best.restore(model); checkpoint_path.parent.mkdir(parents=True, exist_ok=True); torch.save({"state_dict": model.state_dict(), "best_epoch": best.epoch, "validation_macro_f1": best.macro_f1, "validation_balanced_accuracy": best.balanced_accuracy, "weights": WEIGHTS_NAME}, checkpoint_path)
    validation_metrics, _, _, validation_seconds = evaluate(model, validation_loader); total, trainable = parameter_counts(model)
    return {"configuration": label, "augmentation": augment, "epochs_completed": len(history), "best_epoch": best.epoch, "validation_accuracy": validation_metrics["accuracy"], "validation_balanced_accuracy": validation_metrics["balanced_accuracy"], "validation_macro_precision": validation_metrics["macro_precision"], "validation_macro_recall": validation_metrics["macro_recall"], "validation_macro_f1": validation_metrics["macro_f1"], "validation_top3_accuracy": validation_metrics["top3_accuracy"], "duration_seconds": time.perf_counter() - started, "validation_inference_seconds": validation_seconds, "total_parameters": total, "trainable_parameters": trainable, "checkpoint": str(checkpoint_path.relative_to(ROOT)), "history": history}


def _config_hash(config: ImprovedConfig, winner: dict[str, Any]) -> str:
    payload = json.dumps({"config": asdict(config), "winner": {key: winner[key] for key in ("configuration", "augmentation", "checkpoint")}}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _load_checkpoint(model: nn.Module, path: Path) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True); model.load_state_dict(payload["state_dict"])


def run_improved(config_path: Path, manifest_path: Path, overwrite: bool = False) -> dict[str, Any]:
    config = load_improved_config(config_path); summary_path = ROOT / "artifacts/metrics/improved-summary.json"; run_dir = ROOT / "artifacts/runs/improved"; state_path = run_dir / "run-state.json"
    if (summary_path.exists() or state_path.exists()) and not overwrite: raise FileExistsError("Improved results/run state already exist; pass --overwrite explicitly to replace them")
    run_dir.mkdir(parents=True, exist_ok=True); state_path.write_text(json.dumps({"status": "running", "started": time.time()}), encoding="utf-8")
    started = time.perf_counter(); seed_everything(config.seed); manifest = pd.read_csv(manifest_path); validate_no_overlap(manifest)
    if manifest_digest(manifest) != config.manifest_sha256: raise ValueError("Immutable standard manifest hash mismatch")
    if manifest["split"].value_counts().to_dict() != {"train": 10150, "validation": 2175, "test": 2175}: raise ValueError("Immutable split mismatch")
    train_frame = manifest[manifest["split"] == "train"].copy(); validation_frame = manifest[manifest["split"] == "validation"].copy(); guard = TestAccessGuard()
    model_a = build_mobilenet(pretrained=True); freeze_backbone(model_a)
    result_a = _train_stage(model_a, train_frame, validation_frame, config, "A_frozen_head", config.head_epochs, config.head_learning_rate, False, run_dir / "A_frozen_head.pt")
    model_b = build_mobilenet(pretrained=False); _load_checkpoint(model_b, run_dir / "A_frozen_head.pt"); partial_unfreeze(model_b, config.unfrozen_feature_blocks)
    result_b = _train_stage(model_b, train_frame, validation_frame, config, "B_partial_finetune", config.fine_tune_epochs, config.fine_tune_learning_rate, False, run_dir / "B_partial_finetune.pt")
    model_c = build_mobilenet(pretrained=False); _load_checkpoint(model_c, run_dir / "A_frozen_head.pt"); partial_unfreeze(model_c, config.unfrozen_feature_blocks)
    result_c = _train_stage(model_c, train_frame, validation_frame, config, "C_partial_augmentation", config.fine_tune_epochs, config.fine_tune_learning_rate, True, run_dir / "C_partial_augmentation.pt")
    results = [result_a, result_b, result_c]
    winner = sorted(results, key=lambda row: (-row["validation_macro_f1"], -row["validation_balanced_accuracy"], row["duration_seconds"]))[0]
    tuning = pd.DataFrame([{key: value for key, value in row.items() if key != "history"} for row in results]); tuning.to_csv(ROOT / "artifacts/metrics/improved-tuning.csv", index=False)
    config_hash = _config_hash(config, winner); frozen = {"status": "frozen_before_test", "selection_source": "validation_only", "selection_order": ["macro_f1", "balanced_accuracy", "duration_seconds"], "winner": {key: value for key, value in winner.items() if key != "history"}, "config_hash": config_hash, "manifest_sha256": config.manifest_sha256, "test_accesses": 0}
    (run_dir / "frozen-configuration.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8"); print("[improved] CONFIGURATION FROZEN BEFORE TEST\n" + json.dumps(frozen, indent=2), flush=True)
    guard.freeze_configuration(); guard.authorize_test()
    selected = build_mobilenet(pretrained=False); _load_checkpoint(selected, ROOT / winner["checkpoint"])
    if winner["configuration"] == "A_frozen_head": freeze_backbone(selected)
    else: partial_unfreeze(selected, config.unfrozen_feature_blocks)
    test_frame = manifest[manifest["split"] == "test"].copy(); test_loader = _loader(test_frame, improved_transform(config.image_size, False), config, False)
    test_metrics, truth, probabilities, inference_seconds = evaluate(selected, test_loader); total, trainable = parameter_counts(selected)
    per_class = pd.DataFrame([{"class": CLASSES[int(index)], **values} for index, values in test_metrics["per_class"].items()]); per_class.to_csv(ROOT / "artifacts/metrics/improved-per-class.csv", index=False)
    matrix = confusion_matrix(truth, probabilities.argmax(1), labels=np.arange(len(CLASSES))); plt.figure(figsize=(14, 12)); sns.heatmap(matrix, cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES); plt.xlabel("Predicción"); plt.ylabel("Real"); plt.tight_layout(); plt.savefig(ROOT / "reports/figures/confusion-matrix-improved.png", dpi=170); plt.close()
    plt.figure(figsize=(10, 6))
    for result in results:
        history = pd.DataFrame(result["history"]); plt.plot(history["epoch"], history["validation_macro_f1"], marker="o", label=result["configuration"])
    plt.xlabel("Época de etapa"); plt.ylabel("Macro F1 validation"); plt.legend(); plt.tight_layout(); plt.savefig(ROOT / "reports/figures/improved-training-curves.png", dpi=170); plt.close()
    v1 = pd.read_csv(ROOT / "artifacts/metrics/model-comparison.csv"); v1_hog = float(v1.loc[v1["model"] == "hog_linear_svm", "macro_f1"].iloc[0]); comparison = pd.DataFrame({"model": ["HOG v1", "MobileNetV3-Small v2"], "macro_f1_test": [v1_hog, test_metrics["macro_f1"]]}); comparison.plot.bar(x="model", y="macro_f1_test", legend=False, figsize=(8, 5)); plt.ylim(0, 1); plt.ylabel("Macro F1 test"); plt.tight_layout(); plt.savefig(ROOT / "reports/figures/v1-v2-comparison.png", dpi=170); plt.close()
    model_size = (ROOT / winner["checkpoint"]).stat().st_size
    summary = {"profile": "improved_v2", "data_source": "asl_kaggle_standard_manifest_immutable", "seed": config.seed, "manifest_sha256": config.manifest_sha256, "split_counts": {"train": 10150, "validation": 2175, "test": 2175}, "architecture": "MobileNetV3-Small", "weights": WEIGHTS_NAME, "torchvision_weight_file_size_mb": MobileNet_V3_Small_Weights.IMAGENET1K_V1.meta["_file_size"], "image_size": config.image_size, "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD, "source": WEIGHTS_NAME}, "configurations_evaluated": 3, "frozen_configuration": frozen, "test_access_count": guard.accesses, "test_metrics": {key: test_metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "top3_accuracy")}, "inference_seconds": inference_seconds, "inference_ms_per_image": inference_seconds / len(truth) * 1000, "model_size_bytes": model_size, "total_parameters": total, "trainable_parameters": trainable, "v1_hog_test_macro_f1": v1_hog, "v2_improves_v1": bool(test_metrics["macro_f1"] > v1_hog), "total_duration_seconds": time.perf_counter() - started, "environment": environment_metadata(), "external_photographs": "pending"}
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8"); state_path.write_text(json.dumps({"status": "complete", "config_hash": config_hash, "test_accesses": guard.accesses}), encoding="utf-8"); print(json.dumps(summary, indent=2), flush=True); return summary


def verify_improved() -> None:
    paths = [ROOT / "artifacts/metrics/improvement-diagnosis.json", ROOT / "artifacts/metrics/improved-tuning.csv", ROOT / "artifacts/metrics/improved-summary.json", ROOT / "artifacts/metrics/improved-per-class.csv", ROOT / "reports/figures/improved-training-curves.png", ROOT / "reports/figures/confusion-matrix-improved.png", ROOT / "reports/figures/v1-v2-comparison.png"]
    missing = [str(path.relative_to(ROOT)) for path in paths if not path.exists()]
    if missing: raise FileNotFoundError(f"Missing improved artifacts: {missing}")
    summary = json.loads(paths[2].read_text()); assert summary["profile"] == "improved_v2"; assert summary["test_access_count"] == 1; assert summary["manifest_sha256"] == "4512652b6ca528e76a767026ea434803e84106ef1f1335f2f8ebfa29bf12eb15"
    tuning = pd.read_csv(paths[1]); assert len(tuning) == 3; assert set(tuning["configuration"]) == {"A_frozen_head", "B_partial_finetune", "C_partial_augmentation"}
    print("Improved artifacts valid: three validation configurations, one frozen winner, one test access.")
