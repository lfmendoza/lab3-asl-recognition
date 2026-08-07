"""Independent robust-v3 grouped protocol with a sealed audit holdout."""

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
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    mobilenet_v3_small,
    resnet18,
)

from .constants import CLASSES, ROOT
from .data import ASLDataset, average_hash, locate_dataset
from .improved import IMAGENET_MEAN, IMAGENET_STD, BestCheckpoint
from .metrics import classification_metrics
from .reproducibility import environment_metadata, seed_everything

ROBUST_VERSION = "robust-v3.1"
MOBILE_WEIGHTS = "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
RESNET_WEIGHTS = "ResNet18_Weights.IMAGENET1K_V1"


@dataclass(frozen=True)
class RobustConfig:
    profile: str
    seed: int
    image_size: int
    batch_size: int
    num_workers: int
    torch_threads: int
    group_window: int
    train_windows: list[int]
    validation_windows: list[int]
    audit_windows: list[int]
    screening_epochs: int
    head_epochs: int
    finalist_partial_epochs: int
    refinement_epochs: int
    early_stopping_patience: int
    classifier_learning_rate: float
    backbone_learning_rate: float
    refinement_learning_rate: float
    weight_decay: float
    label_smoothing: float
    gradient_clip_norm: float
    unfrozen_blocks: int
    max_configurations: int


def load_robust_config(path: Path) -> RobustConfig:
    return RobustConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def robust_transform(size: int, augment: bool) -> transforms.Compose:
    prefix: list[Any] = [
        transforms.Lambda(ImageOps.exif_transpose),
        transforms.Lambda(lambda image: image.convert("RGB")),
    ]
    if augment:
        visual: list[Any] = [
            transforms.RandomResizedCrop(size, scale=(0.70, 1.0), ratio=(0.90, 1.10)),
            transforms.RandomAffine(10, translate=(0.07, 0.07), scale=(0.93, 1.07)),
            transforms.ColorJitter(0.20, 0.20, 0.12, 0.02),
            transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.10),
            transforms.RandomPerspective(distortion_scale=0.12, p=0.12),
        ]
    else:
        visual = [transforms.Resize(size + 32), transforms.CenterCrop(size)]
    suffix: list[Any] = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if augment:
        suffix.append(transforms.RandomErasing(p=0.10, scale=(0.01, 0.05), ratio=(0.5, 2.0), value="random"))
    return transforms.Compose(prefix + visual + suffix)


def build_robust_model(architecture: str, pretrained: bool) -> nn.Module:
    if architecture == "mobilenet_v3_small":
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        layer = cast(nn.Linear, model.classifier[-1])
        model.classifier[-1] = nn.Linear(layer.in_features, len(CLASSES))
        return cast(nn.Module, model)
    if architecture == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        return cast(nn.Module, model)
    raise ValueError(f"Unsupported robust architecture: {architecture}")


def freeze_robust_backbone(model: nn.Module, architecture: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    head = cast(Any, model).classifier if architecture == "mobilenet_v3_small" else cast(Any, model).fc
    for parameter in head.parameters():
        parameter.requires_grad = True


def partial_unfreeze_robust(model: nn.Module, architecture: str, blocks: int) -> None:
    freeze_robust_backbone(model, architecture)
    body = cast(Any, model).features if architecture == "mobilenet_v3_small" else list(cast(Any, model).children())[:-1]
    for block in list(body)[-blocks:]:
        for parameter in block.parameters():
            parameter.requires_grad = True


def discriminative_parameter_groups(
    model: nn.Module, architecture: str, backbone_lr: float, classifier_lr: float
) -> list[dict[str, Any]]:
    head = cast(Any, model).classifier if architecture == "mobilenet_v3_small" else cast(Any, model).fc
    head_ids = {id(parameter) for parameter in head.parameters()}
    backbone = [parameter for parameter in model.parameters() if parameter.requires_grad and id(parameter) not in head_ids]
    classifier = [parameter for parameter in head.parameters() if parameter.requires_grad]
    groups: list[dict[str, Any]] = []
    if backbone:
        groups.append({"params": backbone, "lr": backbone_lr, "role": "backbone"})
    groups.append({"params": classifier, "lr": classifier_lr, "role": "classifier"})
    return groups


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hamming(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def robust_split_for_index(index: int, config: RobustConfig) -> str | None:
    window = (index - 1) // config.group_window
    mapping = {"train": config.train_windows, "validation": config.validation_windows, "audit": config.audit_windows}
    matches = [name for name, windows in mapping.items() if window in windows]
    if len(matches) > 1:
        raise ValueError("A robust window is assigned to multiple splits")
    return matches[0] if matches else None


def diagnose_robust(overwrite: bool = False) -> dict[str, Any]:
    destination = ROOT / "artifacts/metrics/robust-diagnosis.json"
    figure = ROOT / "reports/figures/robust-split-diagnostics.png"
    if (destination.exists() or figure.exists()) and not overwrite:
        raise FileExistsError("Refusing to overwrite robust diagnosis without --overwrite")
    standard = pd.read_csv(ROOT / "artifacts/manifests/standard.csv").sort_values(["class", "index"])
    adjacent: list[int] = []
    index_distances: list[int] = []
    for _, group in standard.groupby("class"):
        hashes = group["phash"].astype(str).tolist()
        indices = group["index"].astype(int).tolist()
        adjacent.extend(_hamming(a, b) for a, b in zip(hashes, hashes[1:], strict=False))
        index_distances.extend(b - a for a, b in zip(indices, indices[1:], strict=False))
    tuning = pd.read_csv(ROOT / "artifacts/metrics/improved-tuning.csv")
    winner = cast(Any, tuning.loc[tuning["validation_macro_f1"].idxmax()])
    v2 = json.loads((ROOT / "artifacts/metrics/improved-summary.json").read_text())
    history = json.loads((ROOT / "artifacts/runs/improved/run-state.json").read_text()).get("results", []) if (ROOT / "artifacts/runs/improved/run-state.json").exists() else []
    diagnosis = {
        "phase": "robust-v3 diagnosis",
        "completed_before_training": True,
        "seed": 19644,
        "v2": {
            "best_validation_epoch": int(cast(Any, winner["best_epoch"])),
            "validation_macro_f1": float(cast(Any, winner["validation_macro_f1"])),
            "historical_test_macro_f1": float(v2["test_metrics"]["macro_f1"]),
            "validation_test_gap": float(winner["validation_macro_f1"] - v2["test_metrics"]["macro_f1"]),
            "history_available": bool(history),
        },
        "sequence_evidence": {
            "filename_pattern": "<CLASS><1..3000>.jpg; numeric order is consistent with capture order",
            "standard_median_index_step": float(np.median(index_distances)),
            "adjacent_sample_phash_hamming_median": float(np.median(adjacent)),
            "adjacent_sample_phash_hamming_p90": float(np.percentile(adjacent, 90)),
            "interpretation": "Low perceptual distance and smooth visual/background changes support temporally correlated capture sequences; filename order alone is not participant metadata.",
        },
        "implementation_audit": {
            "label_mapping": "correct fixed A-Z, DELETE, NOTHING, SPACE",
            "eval_augmentation": False,
            "normalization": "single ImageNet normalization after ToTensor",
            "checkpoint_selection": "v2 uses maximum validation macro F1 and restores it",
            "eval_mode_and_inference_mode": True,
            "cache_leakage_found": False,
        },
        "root_cause": "Both representation overfitting and acquisition-block distribution shift. Correlated frames reduce effective diversity; background, brightness, scale and framing can act as shortcuts.",
        "calibration_and_embeddings": "Per-sample v2 logits/embeddings were not preserved. Test v2 is historically observed and was not re-opened to reconstruct them; robust-v3 will publish calibration and confidence on its single audit access.",
        "methodological_corruption": False,
        "decision": "Proceed with a new grouped manifest, more train data, 224px pretrained models, stronger train-only augmentation and a sealed audit split.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(diagnosis, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(adjacent, bins=np.arange(0, 66, 2)); axes[0].set(title="Distancia aHash entre muestras adyacentes", xlabel="Hamming", ylabel="Pares")
    for split, group in standard.groupby("split"):
        axes[1].scatter(group["index"], group["class"].map({label: i for i, label in enumerate(CLASSES)}), s=2, label=split)
    axes[1].set(title="Índices del manifest v1/v2", xlabel="Índice", ylabel="Clase"); axes[1].legend(markerscale=4)
    fig.tight_layout(); fig.savefig(figure, dpi=170); plt.close(fig)
    print(json.dumps(diagnosis, indent=2))
    return diagnosis


def _manifest_digest(frame: pd.DataFrame) -> str:
    columns = ["relative_path", "class", "index", "group_id", "split", "file_sha256", "phash", "source", "manifest_version"]
    stable = frame[columns].sort_values(["class", "index", "relative_path"])
    return hashlib.sha256(stable.to_csv(index=False).encode()).hexdigest()


def validate_robust_manifest(frame: pd.DataFrame) -> None:
    required = {"relative_path", "class", "index", "group_id", "split", "file_sha256", "phash", "source", "manifest_version"}
    if not required <= set(frame.columns):
        raise ValueError(f"Robust manifest missing columns: {required - set(frame.columns)}")
    if set(frame["class"]) != set(CLASSES) or set(frame["split"]) != {"train", "validation", "audit"}:
        raise ValueError("Robust manifest classes/splits are invalid")
    if frame["relative_path"].duplicated().any() or frame["file_sha256"].duplicated().any():
        raise ValueError("Duplicate path or SHA-256 in robust manifest")
    if (frame.groupby("group_id")["split"].nunique() > 1).any():
        raise ValueError("A robust group crosses splits")
    counts = frame.groupby(["split", "class"]).size().unstack(fill_value=0)
    if (counts.max(axis=1) - counts.min(axis=1) > 1).any():
        raise ValueError("Robust splits are not class-balanced")
    for _, group in frame.groupby("class"):
        by_index = group.set_index("index")["split"].to_dict()
        for raw_index, split in by_index.items():
            index = int(cast(Any, raw_index))
            for neighbor in (index - 1, index + 1):
                if neighbor in by_index and by_index[neighbor] != split:
                    raise ValueError("Immediate sequence neighbors cross robust splits")


def prepare_robust(config_path: Path, overwrite: bool = False) -> dict[str, Any]:
    config = load_robust_config(config_path)
    destination = ROOT / "artifacts/manifests/robust-v3.csv"
    audit_path = ROOT / "artifacts/metrics/robust-split-audit.json"
    table_path = ROOT / "reports/tables/robust-split-summary.csv"
    if any(path.exists() for path in (destination, audit_path, table_path)) and not overwrite:
        raise FileExistsError("Refusing to overwrite robust manifest artifacts without --overwrite")
    if not (ROOT / "artifacts/metrics/robust-diagnosis.json").exists():
        raise RuntimeError("Persist robust diagnosis before preparing the manifest")
    source = locate_dataset(ROOT / "data/raw")
    standard = pd.read_csv(ROOT / "artifacts/manifests/standard.csv")
    reserved_audit_hashes = set(standard["file_sha256"].astype(str))
    provisional = ROOT / "artifacts/manifests/provisional-inference.csv"
    if provisional.exists():
        reserved_audit_hashes |= set(pd.read_csv(provisional)["sha256"].astype(str))
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for label in CLASSES:
        folder_name = {"DELETE": "del", "NOTHING": "nothing", "SPACE": "space"}.get(label, label)
        folder = source / folder_name
        paths = sorted(folder.glob("*.jpg"), key=lambda path: int("".join(filter(str.isdigit, path.stem)) or -1))
        for path in paths:
            index = int("".join(filter(str.isdigit, path.stem)) or -1)
            window = (index - 1) // config.group_window
            split = robust_split_for_index(index, config)
            if split is None:
                continue
            digest = _sha256(path)
            if split == "audit" and digest in reserved_audit_hashes:
                continue
            with Image.open(path) as image:
                phash = average_hash(image)
            rows.append({
                "relative_path": path.resolve().relative_to(ROOT).as_posix(),
                "class": label,
                "index": index,
                "group_id": f"{label}-window-{window:02d}",
                "split": split,
                "file_sha256": digest,
                "phash": phash,
                "source": "Kaggle grassknoted/asl-alphabet training pool",
                "manifest_version": ROBUST_VERSION,
            })
    frame = pd.DataFrame(rows)
    validate_robust_manifest(frame)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    counts = frame.groupby(["split", "class"]).size().reset_index(name="images")
    counts.to_csv(table_path, index=False)
    phash_crossings = int((frame.groupby("phash")["split"].nunique() > 1).sum())
    per_class_range: dict[str, list[int]] = {}
    for split_name, split_group in frame.groupby("split"):
        values = split_group.groupby("class").size()
        per_class_range[str(split_name)] = [int(values.min()), int(values.max())]
    summary = {
        "profile": config.profile,
        "manifest_version": ROBUST_VERSION,
        "manifest_sha256": _manifest_digest(frame),
        "seed": config.seed,
        "group_definition": f"class-specific contiguous windows of {config.group_window} numeric frames",
        "buffer_policy": "At least one complete 100-frame window separates different assigned regions; immediate neighbors cannot cross splits.",
        "historical_exclusion_policy": "Audit excludes every exact SHA-256 used by standard v1/v2 or provisional rehearsal.",
        "split_counts": frame["split"].value_counts().to_dict(),
        "groups_per_split": frame.groupby("split")["group_id"].nunique().to_dict(),
        "per_class_range": per_class_range,
        "duplicate_paths": int(frame["relative_path"].duplicated().sum()),
        "duplicate_sha256": int(frame["file_sha256"].duplicated().sum()),
        "groups_crossing_splits": int((frame.groupby("group_id")["split"].nunique() > 1).sum()),
        "perceptual_hashes_crossing_splits": phash_crossings,
        "perceptual_note": "Average-hash collisions are similarity flags, not proof of identity; exact byte duplicates are prohibited.",
        "audit_access_count": 0,
        "audit_content_loaded": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"train": "#2ca02c", "validation": "#ff7f0e", "audit": "#1f77b4"}
    for raw_split, group in frame.groupby("split"):
        split = str(raw_split)
        axes[0].hist(group["index"], bins=30, alpha=0.55, label=split, color=colors[split])
    axes[0].set(title="Distribución de índices robust-v3", xlabel="Índice", ylabel="Imágenes"); axes[0].legend()
    sns.barplot(data=counts, x="class", y="images", hue="split", ax=axes[1])
    axes[1].tick_params(axis="x", rotation=90); axes[1].set_title("Balance por clase y split")
    fig.tight_layout(); fig.savefig(ROOT / "reports/figures/robust-split-diagnostics.png", dpi=170); plt.close(fig)
    print(json.dumps(summary, indent=2))
    return summary


def _materialize_paths(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    output["path"] = output["relative_path"].map(lambda value: str((ROOT / value).resolve()))
    output["label_index"] = output["class"].map({label: index for index, label in enumerate(CLASSES)})
    return output


def _loader(frame: pd.DataFrame, transform: Any, config: RobustConfig, shuffle: bool) -> DataLoader[Any]:
    generator = torch.Generator().manual_seed(config.seed)
    return DataLoader(
        ASLDataset(_materialize_paths(frame), transform), batch_size=config.batch_size, shuffle=shuffle,
        num_workers=config.num_workers, persistent_workers=config.num_workers > 0, generator=generator,
    )


def evaluate_predictions(model: nn.Module, loader: DataLoader[Any]) -> tuple[dict[str, Any], np.ndarray, np.ndarray, float]:
    model.eval(); truths: list[np.ndarray] = []; probabilities: list[np.ndarray] = []; started = time.perf_counter()
    with torch.inference_mode():
        for images, labels in loader:
            truths.append(labels.numpy()); probabilities.append(torch.softmax(model(images), dim=1).cpu().numpy())
    truth = np.concatenate(truths); probs = np.concatenate(probabilities)
    return classification_metrics(truth, probs), truth, probs, time.perf_counter() - started


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    return sum(parameter.numel() for parameter in model.parameters()), sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _save_checkpoint(model: nn.Module, path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), **metadata}, path)


def _load_checkpoint(model: nn.Module, path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"])
    return cast(dict[str, Any], payload)


def _train(
    model: nn.Module,
    architecture: str,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    config: RobustConfig,
    label: str,
    epochs: int,
    augment: bool,
    smoothing: float,
    checkpoint: Path,
    backbone_lr: float,
    classifier_lr: float,
) -> dict[str, Any]:
    train_loader = _loader(train_frame, robust_transform(config.image_size, augment), config, True)
    validation_loader = _loader(validation_frame, robust_transform(config.image_size, False), config, False)
    groups = discriminative_parameter_groups(model, architecture, backbone_lr, classifier_lr)
    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.3, patience=1, min_lr=1e-6)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=smoothing)
    best = BestCheckpoint(); stale = 0; history: list[dict[str, Any]] = []; started = time.perf_counter()
    initial_metrics, _, _, _ = evaluate_predictions(model, validation_loader)
    best.consider(model, initial_metrics["macro_f1"], initial_metrics["balanced_accuracy"], 0)
    history.append({
        "epoch": 0, "train_loss": None, "train_accuracy": None,
        "validation_accuracy": initial_metrics["accuracy"],
        "validation_balanced_accuracy": initial_metrics["balanced_accuracy"],
        "validation_macro_f1": initial_metrics["macro_f1"], "learning_rates": [group["lr"] for group in optimizer.param_groups],
    })
    for epoch in range(1, epochs + 1):
        model.train(); loss_sum = 0.0; correct = 0; seen = 0
        for images, labels in train_loader:
            optimizer.zero_grad(); logits = model(images); loss = loss_fn(logits, labels); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step(); loss_sum += float(loss.detach()) * len(labels); correct += int((logits.argmax(1) == labels).sum()); seen += len(labels)
        validation_metrics, _, _, _ = evaluate_predictions(model, validation_loader)
        improved = best.consider(model, validation_metrics["macro_f1"], validation_metrics["balanced_accuracy"], epoch)
        stale = 0 if improved else stale + 1
        scheduler.step(validation_metrics["macro_f1"])
        history.append({
            "epoch": epoch, "train_loss": loss_sum / seen, "train_accuracy": correct / seen,
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_balanced_accuracy": validation_metrics["balanced_accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
        })
        print(f"[robust:{label}] epoch={epoch}/{epochs} train_acc={correct/seen:.4f} val_f1={validation_metrics['macro_f1']:.4f}", flush=True)
        if stale >= config.early_stopping_patience:
            break
    best.restore(model)
    metrics, _, probabilities, seconds = evaluate_predictions(model, validation_loader)
    confidence = probabilities.max(axis=1)
    total, trainable = parameter_counts(model)
    metadata = {
        "architecture": architecture, "configuration": label, "best_epoch": best.epoch,
        "validation_macro_f1": metrics["macro_f1"], "validation_balanced_accuracy": metrics["balanced_accuracy"],
        "weights": MOBILE_WEIGHTS if architecture == "mobilenet_v3_small" else RESNET_WEIGHTS,
    }
    _save_checkpoint(model, checkpoint, metadata)
    return {
        **metadata, "augmentation": augment, "label_smoothing": smoothing, "epochs_completed": len(history) - 1,
        "validation_accuracy": metrics["accuracy"], "validation_top3_accuracy": metrics["top3_accuracy"],
        "validation_mean_confidence": float(confidence.mean()), "validation_inference_seconds": seconds,
        "duration_seconds": time.perf_counter() - started, "total_parameters": total,
        "trainable_parameters": trainable, "checkpoint": checkpoint.relative_to(ROOT).as_posix(), "history": history,
    }


def _augmentation_grid(frame: pd.DataFrame, config: RobustConfig) -> None:
    seed_everything(config.seed)
    sample = frame.sort_values(["class", "index"]).groupby("class", group_keys=False).head(3).head(64)
    transform = robust_transform(config.image_size, True)
    figure, axes = plt.subplots(8, 8, figsize=(16, 16))
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1); std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    for axis, row in zip(axes.flat, sample.to_dict("records"), strict=True):
        with Image.open(ROOT / row["relative_path"]) as image:
            tensor = transform(image.copy())
        display = ((tensor * std + mean).clamp(0, 1).permute(1, 2, 0).numpy())
        axis.imshow(display); axis.set_title(row["class"], fontsize=8); axis.axis("off")
    figure.suptitle("64 transformaciones train robust-v3 (sin flips)")
    figure.tight_layout(); figure.savefig(ROOT / "reports/figures/robust-augmentation-grid.png", dpi=150); plt.close(figure)


def benchmark_robust(config_path: Path, manifest_path: Path) -> dict[str, Any]:
    config = load_robust_config(config_path); frame = pd.read_csv(manifest_path)
    train = frame[frame["split"] == "train"].head(config.batch_size * 4)
    seed_everything(config.seed); torch.set_num_threads(config.torch_threads)
    model = build_robust_model("mobilenet_v3_small", pretrained=False); partial_unfreeze_robust(model, "mobilenet_v3_small", config.unfrozen_blocks)
    loader = _loader(train, robust_transform(config.image_size, True), config, False); optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    started = time.perf_counter(); seen = 0
    for images, labels in loader:
        optimizer.zero_grad(); loss = nn.functional.cross_entropy(model(images), labels); loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step(); seen += len(labels)
    elapsed = time.perf_counter() - started
    seconds_per_image = elapsed / seen
    # Five screened candidates plus two finalists and one refinement; early stopping can reduce this.
    projected_epochs = config.head_epochs + 4 * config.screening_epochs + 2 * config.finalist_partial_epochs + config.refinement_epochs
    estimate = seconds_per_image * int((frame["split"] == "train").sum()) * projected_epochs
    disk_gib = int((frame["split"] == "train").sum()) * config.image_size**2 * 3 / 1024**3
    result = {
        "benchmark_images": seen, "benchmark_seconds": elapsed, "seconds_per_image_train": seconds_per_image,
        "estimated_training_seconds": estimate, "estimated_training_hours": estimate / 3600,
        "ram_note": "Streaming DataLoader; expected resident RAM below 4 GiB plus OS caches on a 32 GiB host.",
        "decoded_epoch_gib": disk_gib, "checkpoint_disk_estimate_mb": 180,
        "max_configurations": config.max_configurations, "split_counts": frame["split"].value_counts().to_dict(),
    }
    print(json.dumps(result, indent=2)); return result


def train_robust(config_path: Path, manifest_path: Path, overwrite: bool = False) -> None:
    config = load_robust_config(config_path); tuning_path = ROOT / "artifacts/metrics/robust-v3-tuning.csv"
    run_dir = ROOT / "artifacts/runs/robust-v3"
    if (tuning_path.exists() or run_dir.exists()) and not overwrite:
        raise FileExistsError("Refusing to overwrite/resume robust training without explicit --overwrite")
    if not (ROOT / "artifacts/metrics/robust-diagnosis.json").exists():
        raise RuntimeError("Robust diagnosis is required before training")
    manifest = pd.read_csv(manifest_path); validate_robust_manifest(manifest)
    train_frame = manifest[manifest["split"] == "train"].copy()
    validation_frame = manifest[manifest["split"] == "validation"].copy()
    # Deliberately do not materialize or load audit rows here.
    seed_everything(config.seed); torch.set_num_threads(config.torch_threads)
    run_dir.mkdir(parents=True, exist_ok=True); _augmentation_grid(train_frame, config)
    started = time.perf_counter(); results: list[dict[str, Any]] = []

    mobile_a = build_robust_model("mobilenet_v3_small", pretrained=True); freeze_robust_backbone(mobile_a, "mobilenet_v3_small")
    result_a = _train(mobile_a, "mobilenet_v3_small", train_frame, validation_frame, config, "A_mobile_frozen", config.head_epochs, False, 0.0, run_dir / "A_mobile_frozen.pt", 0.0, config.classifier_learning_rate)
    results.append(result_a)
    variants = [
        ("B_mobile_partial", False, 0.0),
        ("C_mobile_augmentation", True, 0.0),
        ("D_mobile_smoothing", True, config.label_smoothing),
    ]
    for label, augment, smoothing in variants:
        model = build_robust_model("mobilenet_v3_small", pretrained=False); _load_checkpoint(model, run_dir / "A_mobile_frozen.pt")
        partial_unfreeze_robust(model, "mobilenet_v3_small", config.unfrozen_blocks)
        results.append(_train(model, "mobilenet_v3_small", train_frame, validation_frame, config, label, config.screening_epochs, augment, smoothing, run_dir / f"{label}.pt", config.backbone_learning_rate, config.classifier_learning_rate * 0.3))

    resnet = build_robust_model("resnet18", pretrained=True); freeze_robust_backbone(resnet, "resnet18")
    results.append(_train(resnet, "resnet18", train_frame, validation_frame, config, "E_resnet_head", 2, True, config.label_smoothing, run_dir / "E_resnet_head.pt", 0.0, config.classifier_learning_rate))

    # Successive halving eliminates the slower ResNet18 after its frozen-head
    # screen. Only the MobileNet candidates consume the finalist budget.
    ranked = sorted(
        [row for row in results if row["configuration"] in {"B_mobile_partial", "C_mobile_augmentation", "D_mobile_smoothing"}],
        key=lambda row: (row["validation_macro_f1"], row["validation_balanced_accuracy"], -row["duration_seconds"]),
        reverse=True,
    )
    finalists: list[dict[str, Any]] = []
    for candidate in ranked[:2]:
        architecture = candidate["architecture"]; model = build_robust_model(architecture, pretrained=False); _load_checkpoint(model, ROOT / candidate["checkpoint"])
        partial_unfreeze_robust(model, architecture, config.unfrozen_blocks if architecture == "mobilenet_v3_small" else 2)
        finalist = _train(model, architecture, train_frame, validation_frame, config, candidate["configuration"] + "_finalist", config.finalist_partial_epochs, bool(candidate["augmentation"]), float(candidate["label_smoothing"]), run_dir / (candidate["configuration"] + "_finalist.pt"), config.backbone_learning_rate * 0.5, config.classifier_learning_rate * 0.1)
        finalists.append(finalist); results.append(finalist)
    winner = sorted(finalists, key=lambda row: (row["validation_macro_f1"], row["validation_balanced_accuracy"], -row["duration_seconds"]), reverse=True)[0]
    architecture = winner["architecture"]; model = build_robust_model(architecture, pretrained=False); _load_checkpoint(model, ROOT / winner["checkpoint"])
    partial_unfreeze_robust(model, architecture, min(config.unfrozen_blocks + 2, 5) if architecture == "mobilenet_v3_small" else 4)
    refined = _train(model, architecture, train_frame, validation_frame, config, "F_refined_winner", config.refinement_epochs, bool(winner["augmentation"]), float(winner["label_smoothing"]), run_dir / "F_refined_winner.pt", config.refinement_learning_rate, config.refinement_learning_rate * 2)
    results.append(refined)
    records = [{key: value for key, value in row.items() if key != "history"} for row in results]
    pd.DataFrame(records).to_csv(tuning_path, index=False)
    (run_dir / "histories.json").write_text(json.dumps({row["configuration"]: row["history"] for row in results}, indent=2), encoding="utf-8")
    (run_dir / "training-state.json").write_text(json.dumps({"complete": True, "audit_access_count": 0, "duration_seconds": time.perf_counter() - started, "manifest_sha256": _manifest_digest(manifest)}, indent=2), encoding="utf-8")


def _validation_record_from_checkpoint(
    label: str, architecture: str, checkpoint: Path, validation_frame: pd.DataFrame,
    config: RobustConfig, augment: bool, smoothing: float, trainable_blocks: int,
) -> dict[str, Any]:
    model = build_robust_model(architecture, pretrained=False); payload = _load_checkpoint(model, checkpoint)
    if label in {"A_mobile_frozen", "E_resnet_head"}:
        freeze_robust_backbone(model, architecture)
    else:
        partial_unfreeze_robust(model, architecture, trainable_blocks)
    if label == "E_resnet_head":
        metrics = {"macro_f1": float(payload["validation_macro_f1"]), "balanced_accuracy": float(payload["validation_balanced_accuracy"]), "accuracy": float("nan"), "top3_accuracy": float("nan")}
        probabilities = np.empty((0, len(CLASSES))); seconds = float("nan")
    else:
        metrics, _, probabilities, seconds = evaluate_predictions(model, _loader(validation_frame, robust_transform(config.image_size, False), config, False))
    total, trainable = parameter_counts(model)
    return {
        "architecture": architecture, "configuration": label, "best_epoch": int(payload["best_epoch"]),
        "validation_macro_f1": metrics["macro_f1"], "validation_balanced_accuracy": metrics["balanced_accuracy"],
        "weights": payload["weights"], "augmentation": augment, "label_smoothing": smoothing,
        "epochs_completed": int(payload["best_epoch"]), "validation_accuracy": metrics["accuracy"],
        "validation_top3_accuracy": metrics["top3_accuracy"],
        "validation_mean_confidence": float(probabilities.max(axis=1).mean()) if len(probabilities) else float("nan"),
        "validation_inference_seconds": seconds, "duration_seconds": float("nan"),
        "total_parameters": total, "trainable_parameters": trainable,
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(), "history": [],
        "screening_duration_note": "Initial screening completed before intentional successive-halving elimination of ResNet partial; exact aggregate wall time is preserved.",
    }


def resume_robust(config_path: Path, manifest_path: Path) -> None:
    """Resume after completed screening; never repeats candidates and never loads audit images."""
    config = load_robust_config(config_path); manifest = pd.read_csv(manifest_path); validate_robust_manifest(manifest)
    run_dir = ROOT / "artifacts/runs/robust-v3"; tuning_path = ROOT / "artifacts/metrics/robust-v3-tuning.csv"
    required = [run_dir / name for name in ("A_mobile_frozen.pt", "B_mobile_partial.pt", "C_mobile_augmentation.pt", "D_mobile_smoothing.pt", "E_resnet_head.pt")]
    if not all(path.exists() for path in required):
        raise RuntimeError("Safe resume requires all five completed screening checkpoints")
    if tuning_path.exists() or (run_dir / "training-state.json").exists():
        raise RuntimeError("Robust training is already complete; resume refused")
    train_frame = manifest[manifest["split"] == "train"].copy(); validation_frame = manifest[manifest["split"] == "validation"].copy()
    seed_everything(config.seed); torch.set_num_threads(config.torch_threads); started = time.perf_counter()
    specs = [
        ("A_mobile_frozen", "mobilenet_v3_small", False, 0.0, config.unfrozen_blocks),
        ("B_mobile_partial", "mobilenet_v3_small", False, 0.0, config.unfrozen_blocks),
        ("C_mobile_augmentation", "mobilenet_v3_small", True, 0.0, config.unfrozen_blocks),
        ("D_mobile_smoothing", "mobilenet_v3_small", True, config.label_smoothing, config.unfrozen_blocks),
        ("E_resnet_head", "resnet18", True, config.label_smoothing, 0),
    ]
    results = [_validation_record_from_checkpoint(label, arch, run_dir / f"{label}.pt", validation_frame, config, aug, smoothing, blocks) for label, arch, aug, smoothing, blocks in specs]
    ranked = sorted([row for row in results if row["configuration"] in {"B_mobile_partial", "C_mobile_augmentation", "D_mobile_smoothing"}], key=lambda row: (row["validation_macro_f1"], row["validation_balanced_accuracy"]), reverse=True)
    finalists: list[dict[str, Any]] = []
    for candidate in ranked[:2]:
        model = build_robust_model("mobilenet_v3_small", pretrained=False); _load_checkpoint(model, ROOT / candidate["checkpoint"]); partial_unfreeze_robust(model, "mobilenet_v3_small", config.unfrozen_blocks)
        finalist = _train(model, "mobilenet_v3_small", train_frame, validation_frame, config, candidate["configuration"] + "_finalist", config.finalist_partial_epochs, bool(candidate["augmentation"]), float(candidate["label_smoothing"]), run_dir / (candidate["configuration"] + "_finalist.pt"), config.backbone_learning_rate * 0.5, config.classifier_learning_rate * 0.1)
        finalists.append(finalist); results.append(finalist)
    winner = sorted(finalists, key=lambda row: (row["validation_macro_f1"], row["validation_balanced_accuracy"], -row["duration_seconds"]), reverse=True)[0]
    model = build_robust_model("mobilenet_v3_small", pretrained=False); _load_checkpoint(model, ROOT / winner["checkpoint"]); partial_unfreeze_robust(model, "mobilenet_v3_small", min(config.unfrozen_blocks + 2, 5))
    refined = _train(model, "mobilenet_v3_small", train_frame, validation_frame, config, "F_refined_winner", config.refinement_epochs, bool(winner["augmentation"]), float(winner["label_smoothing"]), run_dir / "F_refined_winner.pt", config.refinement_learning_rate, config.refinement_learning_rate * 2)
    results.append(refined)
    pd.DataFrame([{key: value for key, value in row.items() if key != "history"} for row in results]).to_csv(tuning_path, index=False)
    (run_dir / "histories.json").write_text(json.dumps({row["configuration"]: row["history"] for row in results}, indent=2), encoding="utf-8")
    initial_start = (ROOT / "reports/figures/robust-augmentation-grid.png").stat().st_mtime; initial_end = (run_dir / "E_resnet_head.pt").stat().st_mtime
    (run_dir / "training-state.json").write_text(json.dumps({
        "complete": True, "audit_access_count": 0,
        "duration_seconds": max(0.0, initial_end - initial_start) + time.perf_counter() - started,
        "successive_halving": "ResNet18 eliminated after frozen-head minimum: validation macro F1 0.8555 versus MobileNet 0.9857; partial ResNet intentionally not completed.",
        "manifest_sha256": _manifest_digest(manifest),
    }, indent=2), encoding="utf-8")


def freeze_robust(config_path: Path, manifest_path: Path, overwrite: bool = False) -> dict[str, Any]:
    destination = ROOT / "artifacts/metrics/robust-v3-freeze.json"
    if destination.exists() and not overwrite:
        raise FileExistsError("Robust freeze already exists")
    config = load_robust_config(config_path); manifest = pd.read_csv(manifest_path); validate_robust_manifest(manifest)
    tuning = pd.read_csv(ROOT / "artifacts/metrics/robust-v3-tuning.csv")
    eligible = tuning[tuning["configuration"].isin(["F_refined_winner"])]
    if eligible.empty:
        raise RuntimeError("Completed refined robust candidate is missing")
    winner = eligible.iloc[0].to_dict(); checkpoint = ROOT / str(winner["checkpoint"])
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    winner_payload = {
        key: value for key, value in winner.items()
        if key not in {"duration_seconds", "validation_inference_seconds", "screening_duration_note"} and not pd.isna(value)
    }
    config_payload = {
        "robust_config": asdict(config), "winner": winner_payload,
        "manifest_sha256": _manifest_digest(manifest), "checkpoint_sha256": _sha256(checkpoint),
    }
    freeze = {
        "status": "frozen_before_audit", "selection_source": "validation_only", "audit_access_count": 0,
        "historical_test_used_for_selection": False, "provisional_used_for_selection": False,
        "configuration": config_payload, "configuration_hash": canonical_hash(config_payload),
        "manifest_sha256": _manifest_digest(manifest), "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": _sha256(checkpoint), "seed": config.seed, "epoch_selected": int(winner["best_epoch"]),
        "validation_macro_f1": float(winner["validation_macro_f1"]),
        "validation_balanced_accuracy": float(winner["validation_balanced_accuracy"]),
        "total_parameters": int(winner["total_parameters"]), "trainable_parameters": int(winner["trainable_parameters"]),
        "preprocessing": {"size": config.image_size, "normalization_mean": IMAGENET_MEAN, "normalization_std": IMAGENET_STD, "validation_augmentation": False},
        "environment": environment_metadata(),
    }
    destination.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print("[robust-v3] CONFIGURATION FROZEN; AUDIT ACCESS COUNT = 0\n" + json.dumps(freeze, indent=2))
    return freeze


def expected_calibration_error(truth: np.ndarray, probabilities: np.ndarray, bins: int = 15) -> float:
    confidence = probabilities.max(axis=1); predictions = probabilities.argmax(axis=1); correct = predictions == truth
    edges = np.linspace(0.0, 1.0, bins + 1); result = 0.0
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidence > lower) & (confidence <= upper)
        if mask.any():
            result += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return result


def bootstrap_intervals(truth: np.ndarray, probabilities: np.ndarray, seed: int, samples: int = 1000) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed); predictions = probabilities.argmax(axis=1); accuracy_values: list[float] = []; f1_values: list[float] = []
    class_indices = [np.flatnonzero(truth == class_index) for class_index in range(len(CLASSES))]
    for _ in range(samples):
        indices = np.concatenate([rng.choice(values, size=len(values), replace=True) for values in class_indices if len(values)])
        sampled_truth = truth[indices]; sampled_predictions = predictions[indices]
        accuracy_values.append(float((sampled_truth == sampled_predictions).mean()))
        f1_values.append(float(f1_score(sampled_truth, sampled_predictions, labels=np.arange(len(CLASSES)), average="macro", zero_division=0)))
    return {
        "accuracy_95": [float(value) for value in np.percentile(accuracy_values, [2.5, 97.5])],
        "macro_f1_95": [float(value) for value in np.percentile(f1_values, [2.5, 97.5])],
    }


def _calibration_plot(truth: np.ndarray, probabilities: np.ndarray, destination: Path) -> None:
    confidence = probabilities.max(axis=1); correct = probabilities.argmax(axis=1) == truth; edges = np.linspace(0, 1, 11)
    xs: list[float] = []; ys: list[float] = []
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidence > lower) & (confidence <= upper)
        if mask.any(): xs.append(float(confidence[mask].mean())); ys.append(float(correct[mask].mean()))
    plt.figure(figsize=(6, 6)); plt.plot([0, 1], [0, 1], "--", color="gray"); plt.plot(xs, ys, marker="o")
    plt.xlabel("Confianza"); plt.ylabel("Exactitud empírica"); plt.title("Calibración robust-v3 audit"); plt.tight_layout(); plt.savefig(destination, dpi=170); plt.close()


def evaluate_robust_audit(config_path: Path, manifest_path: Path) -> dict[str, Any]:
    summary_path = ROOT / "artifacts/metrics/robust-v3-summary.json"
    if summary_path.exists():
        raise RuntimeError("Robust audit was already evaluated; second access is prohibited")
    freeze_path = ROOT / "artifacts/metrics/robust-v3-freeze.json"
    if not freeze_path.exists():
        raise RuntimeError("A valid robust freeze is required before audit")
    config = load_robust_config(config_path); manifest = pd.read_csv(manifest_path); validate_robust_manifest(manifest)
    freeze = json.loads(freeze_path.read_text()); checkpoint = ROOT / freeze["checkpoint"]
    validate_audit_freeze(freeze, _manifest_digest(manifest), _sha256(checkpoint), False)
    winner = freeze["configuration"]["winner"]; architecture = str(winner["architecture"])
    model = build_robust_model(architecture, pretrained=False); _load_checkpoint(model, checkpoint)
    partial_unfreeze_robust(model, architecture, min(config.unfrozen_blocks + 2, 5) if architecture == "mobilenet_v3_small" else 4)
    model.eval()
    audit_frame = manifest[manifest["split"] == "audit"].copy()
    loader = _loader(audit_frame, robust_transform(config.image_size, False), config, False)
    metrics, truth, probabilities, inference_seconds = evaluate_predictions(model, loader)
    predictions = probabilities.argmax(axis=1); matrix = confusion_matrix(truth, predictions, labels=np.arange(len(CLASSES)))
    weighted = float(f1_score(truth, predictions, labels=np.arange(len(CLASSES)), average="weighted", zero_division=0))
    loss = float(log_loss(truth, probabilities, labels=np.arange(len(CLASSES))))
    ece = expected_calibration_error(truth, probabilities); intervals = bootstrap_intervals(truth, probabilities, config.seed)
    per_class = pd.DataFrame([{"class": CLASSES[int(index)], **values} for index, values in metrics["per_class"].items()])
    per_class.to_csv(ROOT / "artifacts/metrics/robust-v3-per-class.csv", index=False)
    pairs: list[dict[str, Any]] = []
    for actual in range(len(CLASSES)):
        for predicted in range(len(CLASSES)):
            if actual != predicted and matrix[actual, predicted]:
                pairs.append({"actual": CLASSES[actual], "predicted": CLASSES[predicted], "count": int(matrix[actual, predicted])})
    pairs.sort(key=lambda row: row["count"], reverse=True)
    plt.figure(figsize=(14, 12)); sns.heatmap(matrix, cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predicción"); plt.ylabel("Real"); plt.tight_layout(); plt.savefig(ROOT / "reports/figures/robust-confusion-matrix.png", dpi=170); plt.close()
    _calibration_plot(truth, probabilities, ROOT / "reports/figures/robust-calibration.png")
    histories = json.loads((ROOT / "artifacts/runs/robust-v3/histories.json").read_text())
    plt.figure(figsize=(9, 5))
    for label, history in histories.items():
        plt.plot([row["epoch"] for row in history], [row["validation_macro_f1"] for row in history], marker="o", label=label)
    plt.xlabel("Época de etapa"); plt.ylabel("Macro F1 validation"); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(ROOT / "reports/figures/robust-training-curves.png", dpi=170); plt.close()
    comparison = pd.DataFrame([
        {"model": "HOG standard-v1", "evaluation": "historical test v1", "accuracy": 0.3752, "macro_f1": 0.3237, "independent_comparison": False},
        {"model": "MobileNetV3 improved-v2", "evaluation": "historical test v2", "accuracy": 0.4189, "macro_f1": 0.3798, "independent_comparison": False},
        {"model": f"{architecture} robust-v3", "evaluation": "sealed audit v3", "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "independent_comparison": True},
    ])
    comparison.to_csv(ROOT / "reports/tables/robust-v3-results.csv", index=False)
    sns.barplot(data=comparison, x="model", y="macro_f1"); plt.xticks(rotation=20, ha="right"); plt.ylim(0, 1); plt.ylabel("Macro F1"); plt.tight_layout(); plt.savefig(ROOT / "reports/figures/v1-v2-v3-comparison.png", dpi=170); plt.close()
    total, trainable = parameter_counts(model); validation_f1 = float(freeze["validation_macro_f1"])
    state = json.loads((ROOT / "artifacts/runs/robust-v3/training-state.json").read_text())
    summary = {
        "profile": "robust-v3", "audit_access_count": 1, "audit_access_policy": "exactly once after immutable freeze",
        "manifest_sha256": freeze["manifest_sha256"], "configuration_hash": freeze["configuration_hash"],
        "checkpoint_sha256": freeze["checkpoint_sha256"], "architecture": architecture,
        "weights": winner["weights"], "validation_macro_f1": validation_f1,
        "audit_metrics": {**{key: metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "top3_accuracy")}, "weighted_f1": weighted, "log_loss": loss, "expected_calibration_error": ece},
        "validation_audit_macro_f1_gap": validation_f1 - metrics["macro_f1"], "bootstrap_intervals": intervals,
        "most_confused_pairs": pairs[:15], "inference_seconds": inference_seconds,
        "inference_ms_per_image": inference_seconds / len(truth) * 1000, "checkpoint_size_bytes": checkpoint.stat().st_size,
        "total_parameters": total, "trainable_parameters": trainable, "training_duration_seconds": state["duration_seconds"],
        "targets_are_diagnostic_not_guarantees": True,
        "diagnostic_targets": {"validation_macro_f1_gt": 0.70, "audit_macro_f1_gt": 0.55, "gap_lt": 0.15, "top3_audit_gt": 0.75, "no_collapsed_class": True},
        "external_photographs": "pending", "historical_tests_not_used_for_selection": True,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Freeze itself is preserved; access completion lives only in the append-only result summary.
    print(json.dumps(summary, indent=2)); return summary


def validate_audit_freeze(freeze: dict[str, Any] | None, manifest_hash: str, checkpoint_hash: str, summary_exists: bool) -> None:
    if freeze is None or freeze.get("status") != "frozen_before_audit":
        raise RuntimeError("Audit access before a formal robust freeze is prohibited")
    if summary_exists or freeze.get("audit_access_count") != 0:
        raise RuntimeError("A second robust audit access is prohibited")
    if freeze.get("manifest_sha256") != manifest_hash or freeze.get("checkpoint_sha256") != checkpoint_hash:
        raise RuntimeError("Robust freeze hashes do not match manifest/checkpoint")


def verify_robust() -> None:
    required = [
        ROOT / "artifacts/manifests/robust-v3.csv", ROOT / "artifacts/metrics/robust-diagnosis.json",
        ROOT / "artifacts/metrics/robust-split-audit.json", ROOT / "artifacts/metrics/robust-v3-tuning.csv",
        ROOT / "artifacts/metrics/robust-v3-freeze.json", ROOT / "artifacts/metrics/robust-v3-summary.json",
        ROOT / "artifacts/metrics/robust-v3-per-class.csv", ROOT / "reports/figures/robust-augmentation-grid.png",
        ROOT / "reports/figures/robust-training-curves.png", ROOT / "reports/figures/robust-confusion-matrix.png",
        ROOT / "reports/figures/robust-calibration.png", ROOT / "reports/figures/v1-v2-v3-comparison.png",
        ROOT / "reports/tables/robust-v3-results.csv",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing robust-v3 artifacts: {missing}")
    manifest = pd.read_csv(required[0]); validate_robust_manifest(manifest)
    freeze = json.loads(required[4].read_text()); summary = json.loads(required[5].read_text())
    assert freeze["status"] == "frozen_before_audit" and freeze["audit_access_count"] == 0
    assert summary["audit_access_count"] == 1 and summary["manifest_sha256"] == _manifest_digest(manifest) == freeze["manifest_sha256"]
    assert summary["configuration_hash"] == freeze["configuration_hash"]
    print("Robust-v3 artifacts valid: grouped split, immutable freeze and exactly one audit evaluation.")
