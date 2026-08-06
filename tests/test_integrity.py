import json
from pathlib import Path


def test_smoke_result_integrity() -> None:
    path = Path("artifacts/metrics/smoke.json")
    if not path.exists(): return
    result = json.loads(path.read_text())
    assert result["data_source"] == "synthetic" and result["profile"] == "smoke"

