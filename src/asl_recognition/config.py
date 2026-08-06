from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    profile: str
    seed: int
    image_size: int
    samples_per_class: int
    split: tuple[float, float, float]
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    dropout: float
    channels: tuple[int, ...]
    synthetic: bool


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    required = {field.name for field in Config.__dataclass_fields__.values()}
    missing = required - raw.keys()
    if missing:
        raise ValueError(f"Missing configuration keys: {sorted(missing)}")
    raw = {key: raw[key] for key in required}
    raw["split"] = tuple(raw["split"])
    raw["channels"] = tuple(raw["channels"])
    config = Config(**raw)
    if abs(sum(config.split) - 1.0) > 1e-9:
        raise ValueError("Split proportions must sum to one")
    return config

