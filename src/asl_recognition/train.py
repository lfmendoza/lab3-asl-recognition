import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import Config
from .constants import CLASSES
from .metrics import classification_metrics
from .models import CompactCNN, parameter_count
from .reproducibility import environment_metadata, seed_everything


def synthetic_loaders(config: Config) -> tuple[DataLoader[Any], DataLoader[Any]]:
    generator = torch.Generator().manual_seed(config.seed)
    total = config.samples_per_class * len(CLASSES)
    labels = torch.arange(total) % len(CLASSES)
    images = torch.randn(total, 3, config.image_size, config.image_size, generator=generator) * 0.08
    for i, label in enumerate(labels):
        channel = int(label) % 3; position = (int(label) * 2) % (config.image_size - 8)
        images[i, channel, position:position + 8, position:position + 8] += 1
    cut = int(total * 0.8)
    train = DataLoader(TensorDataset(images[:cut], labels[:cut]), batch_size=config.batch_size, shuffle=True, generator=generator)
    validation = DataLoader(TensorDataset(images[cut:], labels[cut:]), batch_size=config.batch_size)
    return train, validation


def train_smoke(config: Config, output: Path) -> dict[str, Any]:
    seed_everything(config.seed); train_loader, validation_loader = synthetic_loaders(config)
    model = CompactCNN((config.channels[0], config.channels[1]), config.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loss_fn = nn.CrossEntropyLoss(); started = time.perf_counter(); history = []
    for epoch in range(config.epochs):
        model.train(); running = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad(); loss = loss_fn(model(images), labels); loss.backward(); optimizer.step(); running += loss.detach().item()
        history.append({"epoch": epoch + 1, "train_loss": running / len(train_loader)})
    model.eval(); truth = []; scores = []
    infer_started = time.perf_counter()
    with torch.no_grad():
        for images, labels in validation_loader:
            scores.append(torch.softmax(model(images), dim=1).numpy()); truth.extend(labels.tolist())
    inference_seconds = time.perf_counter() - infer_started
    result = classification_metrics(truth, np.concatenate(scores))
    result.update({"profile": "smoke", "data_source": "synthetic", "model": "compact_cnn", "seed": config.seed, "epochs": config.epochs, "sample_size": config.samples_per_class * len(CLASSES), "training_seconds": time.perf_counter() - started, "inference_seconds": inference_seconds, "inference_ms_per_image": inference_seconds / len(truth) * 1000, "parameters": parameter_count(model), "history": history, "environment": environment_metadata(), "warning": "CI/smoke evidence only; not a reportable dataset result."})
    output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
