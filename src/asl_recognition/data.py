import hashlib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from .constants import CLASSES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALIASES = {"del": "DELETE", "nothing": "NOTHING", "space": "SPACE"}


def locate_dataset(root: Path) -> Path:
    candidates = [root, root / "asl_alphabet_train", root / "asl_alphabet_train" / "asl_alphabet_train"]
    for candidate in candidates:
        names = {ALIASES.get(p.name.lower(), p.name.upper()) for p in candidate.glob("*") if p.is_dir()}
        if set(CLASSES) == names:
            return candidate
    for candidate in root.rglob("asl_alphabet_train"):
        try:
            return locate_dataset(candidate)
        except FileNotFoundError:
            pass
    raise FileNotFoundError(f"Could not locate 29-class training directory below {root}")


def _index(path: Path) -> int:
    matches = re.findall(r"\d+", path.stem)
    return int(matches[-1]) if matches else -1


def average_hash(image: Image.Image, size: int = 8) -> str:
    pixels = np.asarray(image.convert("L").resize((size, size)), dtype=np.float32)
    bits = pixels >= pixels.mean()
    return f"{int(''.join('1' if bit else '0' for bit in bits.flat), 2):016x}"


def build_manifest(dataset_dir: Path, validate_pixels: bool = True) -> pd.DataFrame:
    dataset_dir = locate_dataset(dataset_dir)
    rows: list[dict[str, Any]] = []
    for folder in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        label = ALIASES.get(folder.name.lower(), folder.name.upper())
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            row: dict[str, Any] = {"path": str(path.resolve()), "class": label, "index": _index(path), "extension": path.suffix.lower(), "valid": False}
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                row["error"] = "unsupported_extension"
            elif validate_pixels:
                try:
                    with Image.open(path) as image:
                        image.load()
                        row.update(width=image.width, height=image.height, channels=len(image.getbands()), mode=image.mode, phash=average_hash(image), file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), valid=True, error="")
                except (OSError, ValueError) as exc:
                    row["error"] = type(exc).__name__
            else:
                row.update(valid=True, error="", width=None, height=None, channels=None, mode=None, phash=None)
            rows.append(row)
    frame = pd.DataFrame(rows)
    found = set(frame.loc[frame["valid"], "class"])
    if found != set(CLASSES):
        raise ValueError(f"Expected 29 classes, found missing={set(CLASSES)-found}, extra={found-set(CLASSES)}")
    return frame


def assign_blocked_splits(manifest: pd.DataFrame, ratios: tuple[float, float, float], seed: int) -> pd.DataFrame:
    del seed  # deterministic sequence-blocked policy does not shuffle frames
    output = manifest.copy()
    output["split"] = ""
    for _, indices in output[output["valid"]].groupby("class").groups.items():
        ordered = output.loc[list(indices)].sort_values(["index", "path"]).index.to_list()
        n = len(ordered); train_end = int(n * ratios[0]); val_end = train_end + int(n * ratios[1])
        output.loc[ordered[:train_end], "split"] = "train"
        output.loc[ordered[train_end:val_end], "split"] = "validation"
        output.loc[ordered[val_end:], "split"] = "test"
    return output


def deterministic_subsample(manifest: pd.DataFrame, per_class: int) -> pd.DataFrame:
    parts = []
    for _, group in manifest[manifest["valid"]].groupby("class", sort=True):
        if len(group) <= per_class:
            parts.append(group)
        else:
            positions = np.linspace(0, len(group) - 1, per_class, dtype=int)
            parts.append(group.sort_values(["index", "path"]).iloc[positions])
    return pd.concat(parts, ignore_index=True)


def manifest_digest(frame: pd.DataFrame) -> str:
    stable = frame[["class", "index", "path", "split"]].sort_values(["class", "index", "path"])
    return hashlib.sha256(stable.to_csv(index=False).encode()).hexdigest()


def validate_no_overlap(frame: pd.DataFrame) -> None:
    by_split = {name: set(group["path"]) for name, group in frame.groupby("split")}
    names = list(by_split)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            if by_split[left] & by_split[right]:
                raise ValueError("Overlap between " + str(left) + " and " + str(right))
    valid_hashes = frame.dropna(subset=["file_sha256"])
    leaking = valid_hashes.groupby("file_sha256")["split"].nunique()
    if (leaking > 1).any():
        raise ValueError("Byte-identical duplicates cross split boundaries")


def compute_train_stats(frame: pd.DataFrame, image_size: int) -> tuple[list[float], list[float]]:
    if set(frame["split"].unique()) != {"train"}:
        raise ValueError("Normalization statistics must receive train rows only")
    sums = np.zeros(3); squares = np.zeros(3); count = 0
    for path in frame["path"]:
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
            image.thumbnail((image_size, image_size))
            canvas = Image.new("RGB", (image_size, image_size)); canvas.paste(image, ((image_size-image.width)//2, (image_size-image.height)//2))
            arr = np.asarray(canvas, dtype=np.float64) / 255.0
        flat = arr.reshape(-1, 3); sums += flat.sum(0); squares += (flat**2).sum(0); count += len(flat)
    mean = sums / count; std = np.sqrt(squares / count - mean**2)
    return mean.tolist(), std.tolist()


def make_transform(image_size: int, mean: list[float], std: list[float], augment: bool = False) -> transforms.Compose:
    steps: list[Callable[..., Any]] = [transforms.Lambda(ImageOps.exif_transpose), transforms.Lambda(lambda image: image.convert("RGB")), transforms.Resize((image_size, image_size))]
    if augment:
        steps += [transforms.RandomAffine(8, translate=(0.06, 0.06), scale=(0.92, 1.08)), transforms.ColorJitter(0.12, 0.12, 0.06, 0.02)]
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


class ASLDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, frame: pd.DataFrame, transform: Callable[[Image.Image], torch.Tensor]) -> None:
        self.frame = frame.reset_index(drop=True); self.transform = transform
    def __len__(self) -> int: return len(self.frame)
    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.frame.iloc[index]
        with Image.open(row["path"]) as image:
            tensor = self.transform(image.copy())
        return tensor, CLASSES.index(row["class"])
