import json
from pathlib import Path

import pandas as pd


def test_smoke_result_integrity() -> None:
    path = Path("artifacts/metrics/smoke.json")
    if not path.exists(): return
    result = json.loads(path.read_text())
    assert result["data_source"] == "synthetic" and result["profile"] == "smoke"


def test_standard_result_integrity() -> None:
    path = Path("artifacts/metrics/standard-summary.json")
    if not path.exists(): return
    result = json.loads(path.read_text())
    assert result["data_source"] == "asl_kaggle_standard"
    assert result["selection_metric"] == "validation_macro_f1"
    assert result["split_counts"] == {"train": 10150, "validation": 2175, "test": 2175}


def test_improvement_diagnosis() -> None:
    result = json.loads(Path("artifacts/metrics/improvement-diagnosis.json").read_text())
    assert result["methodological_corruption"] is False
    assert result["findings"]["checkpoint_restoration"]["defect_found"] is True


def test_provisional_artifacts_are_explicitly_isolated() -> None:
    summary = json.loads(Path("artifacts/metrics/provisional-summary.json").read_text())
    predictions = pd.read_csv("artifacts/metrics/provisional-predictions.csv")
    manifest = pd.read_csv("artifacts/manifests/provisional-inference.csv")
    assert summary["provisional"] is True
    assert summary["training_or_selection_performed"] is False
    assert summary["sample_count"] == len(predictions) == len(manifest) == 5
    assert set(manifest["true_label"]) == {"A", "C", "L", "V", "Y"}
    assert Path("reports/figures/provisional-inference.png").is_file()
