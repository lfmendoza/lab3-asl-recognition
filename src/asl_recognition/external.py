import re
from pathlib import Path

import pandas as pd

from .constants import CLASSES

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
