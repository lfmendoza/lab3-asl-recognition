"""CPU-oriented end-to-end standard experiment.

Hyperparameters are selected on validation only.  The test loader is created and
consumed only after every final model configuration has been frozen.
"""

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from .classical import fit_linear_svm, hog_features
from .config import Config
from .constants import CLASSES, ROOT
from .data import (
    ASLDataset,
    compute_train_stats,
    make_transform,
    manifest_digest,
    validate_no_overlap,
)
from .metrics import classification_metrics
from .models import MLP, CompactCNN, DeepCNN, parameter_count
from .reproducibility import environment_metadata, seed_everything


@dataclass(frozen=True)
class NeuralSpec:
    model: str
    channels: tuple[int, ...] = ()
    hidden: int = 0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.3
    batch_size: int = 64


def _model(spec: NeuralSpec, image_size: int) -> nn.Module:
    if spec.model == "compact_cnn":
        return CompactCNN((spec.channels[0], spec.channels[1]), spec.dropout)
    if spec.model == "deep_cnn":
        return DeepCNN((spec.channels[0], spec.channels[1], spec.channels[2]), spec.dropout)
    if spec.model == "mlp":
        return MLP(spec.hidden, spec.dropout, image_size)
    raise ValueError(f"Unknown model: {spec.model}")


def _loader(frame: pd.DataFrame, transform: Any, batch_size: int, shuffle: bool, seed: int) -> DataLoader[Any]:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(ASLDataset(frame, transform), batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=generator)


def _predict(model: nn.Module, loader: DataLoader[Any], loss_fn: nn.Module) -> tuple[list[int], np.ndarray, float, float]:
    model.eval(); truth: list[int] = []; probabilities: list[np.ndarray] = []; total_loss = 0.0
    started = time.perf_counter()
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images); total_loss += loss_fn(logits, labels).detach().item() * len(labels)
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy()); truth.extend(labels.tolist())
    elapsed = time.perf_counter() - started
    return truth, np.concatenate(probabilities), total_loss / len(truth), elapsed


def _train_neural(
    spec: NeuralSpec,
    config: Config,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    mean: list[float],
    std: list[float],
    epochs: int,
    patience: int,
    augment: bool,
    label: str,
) -> tuple[nn.Module, dict[str, Any]]:
    seed_everything(config.seed)
    train_transform = make_transform(config.image_size, mean, std, augment)
    eval_transform = make_transform(config.image_size, mean, std)
    train_loader = _loader(train_frame, train_transform, spec.batch_size, True, config.seed)
    validation_loader = _loader(validation_frame, eval_transform, spec.batch_size, False, config.seed)
    model = _model(spec, config.image_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay)
    loss_fn = nn.CrossEntropyLoss(); history: list[dict[str, float | int]] = []
    best_loss = float("inf"); best_state: dict[str, torch.Tensor] | None = None; stale = 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train(); train_loss = 0.0; correct = 0; seen = 0
        for images, labels in train_loader:
            optimizer.zero_grad(); logits = model(images); loss = loss_fn(logits, labels)
            loss.backward(); optimizer.step()
            train_loss += loss.detach().item() * len(labels); correct += int((logits.argmax(1) == labels).sum()); seen += len(labels)
        val_truth, val_prob, val_loss, _ = _predict(model, validation_loader, loss_fn)
        val_accuracy = float((val_prob.argmax(1) == np.asarray(val_truth)).mean())
        history.append({"epoch": epoch, "train_loss": train_loss / seen, "train_accuracy": correct / seen, "validation_loss": val_loss, "validation_accuracy": val_accuracy})
        print(f"[{label}] epoch {epoch}/{epochs} train_loss={train_loss/seen:.4f} val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss; best_state = copy.deepcopy(model.state_dict()); stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"[{label}] early stopping at epoch {epoch}", flush=True); break
    if best_state is None:
        raise RuntimeError("Training produced no checkpoint")
    model.load_state_dict(best_state)
    val_truth, val_prob, _, val_seconds = _predict(model, validation_loader, loss_fn)
    result = classification_metrics(val_truth, val_prob)
    result.update({"label": label, "spec": asdict(spec), "augment": augment, "epochs_completed": len(history), "best_validation_loss": best_loss, "training_seconds": time.perf_counter() - started, "validation_inference_seconds": val_seconds, "parameters": parameter_count(model), "history": history})
    return model, result


def _neural_grid(config: Config) -> dict[str, list[NeuralSpec]]:
    return {
        "compact_cnn": [
            NeuralSpec("compact_cnn", (16, 32), learning_rate=1e-3, dropout=0.25, batch_size=64),
            NeuralSpec("compact_cnn", (24, 48), learning_rate=1e-3, dropout=0.30, batch_size=64),
            NeuralSpec("compact_cnn", (16, 32), learning_rate=3e-4, weight_decay=1e-3, dropout=0.35, batch_size=64),
            NeuralSpec("compact_cnn", (24, 48), learning_rate=3e-4, dropout=0.25, batch_size=32),
        ],
        "deep_cnn": [
            NeuralSpec("deep_cnn", (16, 32, 64), learning_rate=1e-3, dropout=0.25, batch_size=64),
            NeuralSpec("deep_cnn", tuple(config.channels[:3]), learning_rate=1e-3, dropout=config.dropout, batch_size=config.batch_size),
            NeuralSpec("deep_cnn", (24, 48, 96), learning_rate=3e-4, weight_decay=1e-3, dropout=0.40, batch_size=64),
            NeuralSpec("deep_cnn", (32, 64, 96), learning_rate=3e-4, dropout=0.30, batch_size=32),
        ],
        "mlp": [
            NeuralSpec("mlp", hidden=128, learning_rate=1e-3, weight_decay=1e-4, dropout=0.40, batch_size=64),
            NeuralSpec("mlp", hidden=256, learning_rate=3e-4, weight_decay=1e-3, dropout=0.50, batch_size=64),
        ],
    }


def _load_rgb(frame: pd.DataFrame, size: int) -> np.ndarray:
    images = np.empty((len(frame), size, size, 3), dtype=np.uint8)
    for i, path in enumerate(frame["path"]):
        with Image.open(path) as raw:
            images[i] = np.asarray(ImageOps.exif_transpose(raw).convert("RGB").resize((size, size)))
    return images


def _softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=1, keepdims=True); exponential = np.exp(scores)
    return exponential / exponential.sum(axis=1, keepdims=True)


def _run_eda(manifest: pd.DataFrame, figures: Path, tables: Path) -> dict[str, Any]:
    train_sample = manifest[manifest["split"] == "train"].groupby("class", sort=True).head(12)
    images = _load_rgb(train_sample, 64).astype(np.float32) / 255.0
    rows: list[dict[str, Any]] = []
    for label, image in zip(train_sample["class"].tolist(), images, strict=True):
        rows.append({"class": str(label), "brightness": float(image.mean()), "contrast": float(image.std()), "red": float(image[..., 0].mean()), "green": float(image[..., 1].mean()), "blue": float(image[..., 2].mean())})
    statistics = pd.DataFrame(rows); statistics.to_csv(tables / "eda-image-statistics.csv", index=False)
    counts = manifest.groupby(["class", "split"]).size().unstack(fill_value=0).reindex(CLASSES)
    counts.to_csv(tables / "class-distribution.csv")
    counts.plot(kind="bar", stacked=True, figsize=(13, 4)); plt.ylabel("Imágenes"); plt.tight_layout(); plt.savefig(figures / "class-distribution.png", dpi=160); plt.close()
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    selected = manifest[manifest["class"].isin(["A", "B", "C", "M", "U"])].groupby("class").head(2)
    for axis, path, label, index in zip(axes.flat, selected["path"], selected["class"], selected["index"], strict=True):
        with Image.open(path) as image: axis.imshow(ImageOps.exif_transpose(image).convert("RGB"))
        axis.set_title(f"{label} · {index}"); axis.axis("off")
    plt.tight_layout(); plt.savefig(figures / "examples-five-letters.png", dpi=160); plt.close()
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    examples_a = manifest[manifest["class"] == "A"].iloc[::50].head(8)
    for axis, path, index in zip(axes.flat, examples_a["path"], examples_a["index"], strict=True):
        with Image.open(path) as image: axis.imshow(ImageOps.exif_transpose(image).convert("RGB"))
        axis.set_title(f"A · {index}"); axis.axis("off")
    plt.tight_layout(); plt.savefig(figures / "intraclass-A.png", dpi=160); plt.close()
    fig, axes = plt.subplots(2, 3, figsize=(8, 5))
    similar = manifest[manifest["class"].isin(["M", "N", "S", "U", "V", "R"])].groupby("class").head(1)
    for axis, path, label in zip(axes.flat, similar["path"], similar["class"], strict=True):
        with Image.open(path) as image: axis.imshow(ImageOps.exif_transpose(image).convert("RGB"))
        axis.set_title(str(label)); axis.axis("off")
    plt.tight_layout(); plt.savefig(figures / "visually-similar-classes.png", dpi=160); plt.close()
    statistics.boxplot(column="brightness", by="class", figsize=(13, 4), rot=90); plt.suptitle(""); plt.title("Brillo por clase (muestra train)"); plt.tight_layout(); plt.savefig(figures / "brightness-by-class.png", dpi=160); plt.close()
    resolution_counts: dict[str, int] = {}
    resolution_table = manifest.groupby(["width", "height"]).size().reset_index(name="count")
    for width, height, count in resolution_table.itertuples(index=False, name=None):
        resolution_counts[f"{int(width)}x{int(height)}"] = int(count)
    return {"formats": manifest["extension"].value_counts().to_dict(), "resolutions": resolution_counts, "channels": {str(k): int(v) for k, v in manifest["channels"].value_counts().items()}, "brightness_mean": float(statistics["brightness"].mean()), "contrast_mean": float(statistics["contrast"].mean()), "rgb_mean_sample": statistics[["red", "green", "blue"]].mean().to_dict()}


def _save_confusion(truth: list[int], probabilities: np.ndarray, path: Path) -> None:
    matrix = confusion_matrix(truth, probabilities.argmax(1), labels=np.arange(len(CLASSES)))
    plt.figure(figsize=(14, 12)); sns.heatmap(matrix, cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predicción"); plt.ylabel("Real"); plt.tight_layout(); plt.savefig(path, dpi=170); plt.close()


def run_standard(config: Config, manifest_path: Path, output_root: Path = ROOT) -> dict[str, Any]:
    if config.synthetic or config.profile != "standard": raise ValueError("run_standard requires the real standard profile")
    seed_everything(config.seed); overall_started = time.perf_counter()
    manifest = pd.read_csv(manifest_path); validate_no_overlap(manifest)
    expected = {"train": 10150, "validation": 2175, "test": 2175}
    if manifest["split"].value_counts().to_dict() != expected or manifest["class"].nunique() != 29: raise ValueError("Unexpected standard manifest")
    train_frame = manifest[manifest["split"] == "train"].copy(); validation_frame = manifest[manifest["split"] == "validation"].copy()
    metrics_dir = output_root / "artifacts/metrics"; figures = output_root / "reports/figures"; tables = output_root / "reports/tables"; runs = output_root / "artifacts/runs/standard"
    for directory in (metrics_dir, figures, tables, runs): directory.mkdir(parents=True, exist_ok=True)
    print("[standard] computing train-only normalization", flush=True); mean, std = compute_train_stats(train_frame, config.image_size)
    eda = _run_eda(manifest, figures, tables)
    grid = _neural_grid(config); tuning_rows: list[dict[str, Any]] = []; winners: dict[str, NeuralSpec] = {}
    tuning_epochs = 4; patience = 2
    for family, specs in grid.items():
        family_results = []
        for number, spec in enumerate(specs, 1):
            label = f"tune-{family}-{number}"; _, result = _train_neural(spec, config, train_frame, validation_frame, mean, std, tuning_epochs, patience, False, label)
            family_results.append((spec, result)); tuning_rows.append({"family": family, "trial": number, **asdict(spec), "epochs": result["epochs_completed"], "duration_seconds": result["training_seconds"], "best_validation_loss": result["best_validation_loss"], "validation_accuracy": result["accuracy"], "validation_macro_f1": result["macro_f1"], "seed": config.seed})
        winners[family] = max(family_results, key=lambda item: item[1]["macro_f1"])[0]
        print(f"[standard] winner {family}: {winners[family]}", flush=True)
    pd.DataFrame(tuning_rows).to_csv(tables / "neural-tuning.csv", index=False)
    final_models: dict[str, tuple[nn.Module, dict[str, Any]]] = {}
    for family, spec in winners.items():
        final_models[family] = _train_neural(spec, config, train_frame, validation_frame, mean, std, config.epochs, 3, False, f"final-{family}")
    cnn_family = max(("compact_cnn", "deep_cnn"), key=lambda name: final_models[name][1]["macro_f1"])
    final_models[f"{cnn_family}_augmentation"] = _train_neural(winners[cnn_family], config, train_frame, validation_frame, mean, std, config.epochs, 3, True, f"final-{cnn_family}-augmentation")

    print("[standard] extracting HOG train/validation", flush=True); hog_started = time.perf_counter()
    train_rgb = _load_rgb(train_frame, config.image_size); validation_rgb = _load_rgb(validation_frame, config.image_size)
    y_train = np.array([CLASSES.index(label) for label in train_frame["class"]]); y_validation = np.array([CLASSES.index(label) for label in validation_frame["class"]])
    svm_trials = []; best_svm: tuple[tuple[int, int], float, Any, dict[str, Any]] | None = None
    for cells in ((8, 8), (16, 16)):
        train_hog = hog_features(train_rgb, cells); validation_hog = hog_features(validation_rgb, cells)
        for c in (0.1, 1.0):
            started = time.perf_counter(); svm = fit_linear_svm(train_hog, y_train, c)
            val_prob = _softmax(svm.decision_function(validation_hog)); result = classification_metrics(y_validation, val_prob)
            row = {"family": "hog_linear_svm", "pixels_per_cell": str(cells), "C": c, "duration_seconds": time.perf_counter() - started, "validation_accuracy": result["accuracy"], "validation_macro_f1": result["macro_f1"], "seed": config.seed}; svm_trials.append(row)
            if best_svm is None or result["macro_f1"] > best_svm[3]["macro_f1"]: best_svm = (cells, c, svm, result)
    pd.DataFrame(svm_trials).to_csv(tables / "svm-tuning.csv", index=False)
    assert best_svm is not None

    # Test is opened only here, after all hyperparameters and augmentation choices are frozen.
    print("[standard] configurations frozen; opening test exactly once per final model", flush=True)
    test_frame = manifest[manifest["split"] == "test"].copy(); eval_transform = make_transform(config.image_size, mean, std); loss_fn = nn.CrossEntropyLoss()
    comparison_rows = []; split_rows = []; per_class_rows = []; test_predictions: dict[str, tuple[list[int], np.ndarray]] = {}
    for name, (model, result) in final_models.items():
        torch.save(model.state_dict(), runs / f"{name}.pt")
        for split_name, frame in (("train", train_frame), ("validation", validation_frame), ("test", test_frame)):
            loader = _loader(frame, eval_transform, winners[name.replace("_augmentation", "")].batch_size, False, config.seed)
            truth, probabilities, loss, seconds = _predict(model, loader, loss_fn); metrics = classification_metrics(truth, probabilities)
            split_rows.append({"model": name, "split": split_name, "loss": loss, **{key: metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "top3_accuracy")}})
            if split_name == "test":
                test_predictions[name] = (truth, probabilities); comparison_rows.append({"model": name, **{key: metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "top3_accuracy")}, "training_seconds": result["training_seconds"], "inference_seconds": seconds, "inference_ms_per_image": seconds / len(truth) * 1000, "parameters": result["parameters"], "epochs": result["epochs_completed"]})
                for index, values in metrics["per_class"].items(): per_class_rows.append({"model": name, "class": CLASSES[int(index)], **values})
        pd.DataFrame(result["history"]).to_csv(tables / f"history-{name}.csv", index=False)
    cells, c, svm, svm_validation = best_svm
    train_hog = hog_features(train_rgb, cells); validation_hog = hog_features(validation_rgb, cells); test_rgb = _load_rgb(test_frame, config.image_size); test_hog = hog_features(test_rgb, cells)
    for split_name, labels, features in (("train", y_train, train_hog), ("validation", y_validation, validation_hog), ("test", np.array([CLASSES.index(label) for label in test_frame["class"]]), test_hog)):
        started = time.perf_counter(); probabilities = _softmax(svm.decision_function(features)); seconds = time.perf_counter() - started; metrics = classification_metrics(labels, probabilities)
        split_rows.append({"model": "hog_linear_svm", "split": split_name, "loss": np.nan, **{key: metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "top3_accuracy")}})
        if split_name == "test":
            truth = labels.tolist(); test_predictions["hog_linear_svm"] = (truth, probabilities); comparison_rows.append({"model": "hog_linear_svm", **{key: metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "top3_accuracy")}, "training_seconds": time.perf_counter() - hog_started, "inference_seconds": seconds, "inference_ms_per_image": seconds / len(labels) * 1000, "parameters": np.nan, "epochs": np.nan})
            for index, values in metrics["per_class"].items(): per_class_rows.append({"model": "hog_linear_svm", "class": CLASSES[int(index)], **values})
    comparison = pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False); comparison.to_csv(metrics_dir / "model-comparison.csv", index=False)
    pd.DataFrame(split_rows).to_csv(metrics_dir / "split-metrics.csv", index=False); pd.DataFrame(per_class_rows).to_csv(metrics_dir / "per-class.csv", index=False)
    validation_metrics = pd.DataFrame(split_rows); validation_metrics = validation_metrics[validation_metrics["split"] == "validation"]
    best_name = str(validation_metrics.sort_values("macro_f1", ascending=False).iloc[0]["model"])
    best_truth, best_probabilities = test_predictions[best_name]; _save_confusion(best_truth, best_probabilities, figures / "confusion-matrix-best.png")
    errors = []
    for path, truth_label, prediction, probability in zip(test_frame["path"], best_truth, best_probabilities.argmax(1), best_probabilities.max(1), strict=True):
        if truth_label != prediction: errors.append({"path": str(Path(path).relative_to(ROOT)), "true": CLASSES[truth_label], "predicted": CLASSES[int(prediction)], "confidence": float(probability)})
    errors_frame = pd.DataFrame(errors).sort_values("confidence", ascending=False); errors_frame.head(100).to_csv(tables / "representative-errors.csv", index=False)
    if not errors_frame.empty: errors_frame.groupby(["true", "predicted"]).size().sort_values(ascending=False).head(20).rename("count").to_csv(tables / "confused-pairs.csv")
    plt.figure(figsize=(11, 6))
    for name, (_, result) in final_models.items():
        history = pd.DataFrame(result["history"]); plt.plot(history["epoch"], history["validation_loss"], marker="o", label=name)
    plt.xlabel("Época"); plt.ylabel("Validation loss"); plt.legend(); plt.tight_layout(); plt.savefig(figures / "training-loss-curves.png", dpi=170); plt.close()
    plt.figure(figsize=(11, 6))
    for name, (_, result) in final_models.items():
        history = pd.DataFrame(result["history"]); plt.plot(history["epoch"], history["validation_accuracy"], marker="o", label=name)
    plt.xlabel("Época"); plt.ylabel("Validation accuracy"); plt.legend(); plt.tight_layout(); plt.savefig(figures / "training-accuracy-curves.png", dpi=170); plt.close()
    comparison.plot.bar(x="model", y="macro_f1", legend=False, figsize=(10, 5)); plt.ylim(0, 1); plt.ylabel("Macro F1 test"); plt.tight_layout(); plt.savefig(figures / "model-comparison.png", dpi=170); plt.close()
    summary = {"profile": "standard", "data_source": "asl_kaggle_standard", "seed": config.seed, "manifest_sha256": manifest_digest(manifest), "split_counts": expected, "normalization": {"mean": mean, "std": std, "source": "train_only"}, "search_space": {"neural_trials": sum(len(value) for value in grid.values()), "svm_trials": 4, "total_trials": sum(len(value) for value in grid.values()) + 4}, "winning_specs": {key: asdict(value) for key, value in winners.items()}, "augmentation_base_cnn": cnn_family, "svm_winner": {"pixels_per_cell": cells, "C": c, "validation_macro_f1": svm_validation["macro_f1"]}, "selected_model": best_name, "selection_metric": "validation_macro_f1", "total_duration_seconds": time.perf_counter() - overall_started, "environment": environment_metadata(), "eda": eda, "test_access_policy": "One final evaluation per frozen model; never used for selection.", "checkpoint_directory": str(runs.relative_to(ROOT))}
    (metrics_dir / "standard-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True); return summary
