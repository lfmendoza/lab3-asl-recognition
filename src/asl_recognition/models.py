from typing import cast

import torch
from torch import nn

from .constants import CLASSES


class CompactCNN(nn.Module):
    def __init__(self, channels: tuple[int, int] = (16, 32), dropout: float = 0.25) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, channels[0], 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(channels[0], channels[1], 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(channels[1] * 16 * 16, len(CLASSES)))
    def forward(self, x: torch.Tensor) -> torch.Tensor: return cast(torch.Tensor, self.classifier(self.features(x)))


class DeepCNN(nn.Module):
    def __init__(self, channels: tuple[int, int, int] = (24, 48, 96), dropout: float = 0.3) -> None:
        super().__init__(); layers: list[nn.Module] = []; incoming = 3
        for outgoing in channels:
            layers += [nn.Conv2d(incoming, outgoing, 3, padding=1), nn.BatchNorm2d(outgoing), nn.ReLU(), nn.MaxPool2d(2)]; incoming = outgoing
        self.features = nn.Sequential(*layers); self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(channels[-1], len(CLASSES)))
    def forward(self, x: torch.Tensor) -> torch.Tensor: return cast(torch.Tensor, self.classifier(self.features(x)))


class MLP(nn.Module):
    def __init__(self, hidden: int = 256, dropout: float = 0.4, image_size: int = 64) -> None:
        super().__init__(); self.network = nn.Sequential(nn.Flatten(), nn.Linear(3 * image_size * image_size, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, len(CLASSES)))
    def forward(self, x: torch.Tensor) -> torch.Tensor: return cast(torch.Tensor, self.network(x))


def parameter_count(model: nn.Module) -> int: return sum(p.numel() for p in model.parameters() if p.requires_grad)
