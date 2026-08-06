from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from asl_recognition.constants import CLASSES


@pytest.fixture
def tiny_manifest(tmp_path: Path) -> pd.DataFrame:
    rows = []
    for label in CLASSES:
        folder = tmp_path / label; folder.mkdir()
        for index in range(4):
            path = folder / f"{label}{index}.jpg"
            Image.new("RGB", (20, 20), (index * 40, len(label) * 20, 100)).save(path)
            rows.append({"path": str(path), "class": label, "index": index, "extension": ".jpg", "valid": True, "width": 20, "height": 20, "channels": 3, "mode": "RGB", "phash": f"{label}-{index}", "file_sha256": f"sha-{label}-{index}"})
    return pd.DataFrame(rows)
