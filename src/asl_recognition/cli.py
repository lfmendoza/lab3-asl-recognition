import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .config import load_config
from .constants import CLASSES, KAGGLE_SLUG, ROOT
from .data import (
    assign_blocked_splits,
    build_manifest,
    deterministic_subsample,
    locate_dataset,
    manifest_digest,
    validate_no_overlap,
)
from .external import (
    evaluate_external,
    external_manifest,
    validate_external_requirements,
    verify_external,
)
from .improved import run_improved, verify_improved
from .provisional import evaluate_provisional, verify_provisional
from .robust import (
    benchmark_robust,
    diagnose_robust,
    evaluate_robust_audit,
    freeze_robust,
    prepare_robust,
    resume_robust,
    train_robust,
    verify_robust,
)
from .standard import run_standard
from .train import train_smoke


def download(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if (ROOT / "data/raw/asl_alphabet_train").exists():
        print("Dataset already present; download skipped."); return
    subprocess.run([sys.executable, "-m", "kaggle", "datasets", "download", "-d", KAGGLE_SLUG, "-p", str(destination), "--unzip"], check=True)


def prepare(config_path: Path, fast: bool = False) -> None:
    config = load_config(config_path); source = locate_dataset(ROOT / "data/raw")
    started = time.perf_counter(); manifest = build_manifest(source, validate_pixels=not fast)
    sampled = deterministic_subsample(manifest, config.samples_per_class)
    sampled = assign_blocked_splits(sampled, config.split, config.seed)
    if not fast: validate_no_overlap(sampled)
    destination = ROOT / "artifacts/manifests"; destination.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(destination / f"{config.profile}.csv", index=False)
    phash_crossings = int((sampled.groupby("phash")["split"].nunique() > 1).sum()) if not fast else None
    summary = {"profile": config.profile, "dataset": KAGGLE_SLUG, "source_images": len(manifest), "sample_images": len(sampled), "classes": len(set(sampled["class"])), "invalid_images": int((~manifest["valid"]).sum()), "split_counts": sampled["split"].value_counts().to_dict(), "manifest_sha256": manifest_digest(sampled), "elapsed_seconds": time.perf_counter()-started, "perceptual_hashes_crossing_splits": phash_crossings, "sequence_policy": "per-class numeric-order contiguous blocks; 70/15/15", "limitations": "Sequential blocks reduce adjacent-frame leakage; byte-identical duplicate overlap is rejected. Average-hash collisions are reported as a similarity diagnostic, not treated as proof of identity."}
    (destination / f"{config.profile}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def benchmark(config_path: Path) -> None:
    config = load_config(config_path); images = config.samples_per_class * len(CLASSES)
    smoke = ROOT / "artifacts/metrics/smoke.json"
    if not smoke.exists(): raise SystemExit("Run train-smoke first to obtain a CPU benchmark")
    record = json.loads(smoke.read_text()); per_image_epoch = record["training_seconds"] / max(record["sample_size"] * record["epochs"], 1)
    trials = 14  # 4 compact + 4 deep + 2 MLP + 4 HOG/SVM
    seconds = per_image_epoch * images * (10 * 4 + config.epochs * 4)
    gib = images * config.image_size * config.image_size * 3 * 4 / 1024**3
    print(f"Standard: {images:,} images; up to {trials} configurations; estimate {seconds/3600:.2f} h CPU; ~{gib:.2f} GiB decoded float tensors (streaming lowers resident memory).")
    print("This is an extrapolation from synthetic smoke data, not a guarantee. Do not start if >1 h without explicit confirmation.")


def external_check() -> None:
    frame = external_manifest(ROOT / ".local/group-signs")
    path = ROOT / "artifacts/external/manifest.csv"; path.parent.mkdir(parents=True, exist_ok=True); frame.to_csv(path, index=False)
    issues = validate_external_requirements(frame)
    print("\n".join(issues) if issues else "External photographs satisfy structural requirements.")
    if issues: raise SystemExit(2)


def verify_published() -> None:
    required = [ROOT / "artifacts/metrics/smoke.json", ROOT / "artifacts/manifests/standard.json", ROOT / "artifacts/metrics/standard-summary.json", ROOT / "artifacts/metrics/model-comparison.csv", ROOT / "deliverables/Laboratorio_3_ASL_Recognition.html", ROOT / "deliverables/Laboratorio_3_ASL_Recognition.pdf"]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing: raise SystemExit(f"Missing published artifacts: {missing}")
    smoke = json.loads(required[0].read_text()); assert smoke["data_source"] == "synthetic"
    standard = json.loads(required[2].read_text()); assert standard["data_source"] == "asl_kaggle_standard"
    print("Published standard artifacts are valid; smoke metrics remain explicitly synthetic and separate.")


def main() -> None:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    get = sub.add_parser("download"); get.add_argument("--destination", type=Path, default=ROOT / "data/raw")
    prep = sub.add_parser("prepare"); prep.add_argument("--config", type=Path, required=True); prep.add_argument("--fast", action="store_true")
    train = sub.add_parser("train-smoke"); train.add_argument("--config", type=Path, default=ROOT / "configs/smoke.yaml"); train.add_argument("--output", type=Path, default=ROOT / "artifacts/metrics/smoke.json")
    bench = sub.add_parser("benchmark"); bench.add_argument("--config", type=Path, default=ROOT / "configs/standard.yaml")
    standard = sub.add_parser("train-standard"); standard.add_argument("--config", type=Path, default=ROOT / "configs/standard.yaml"); standard.add_argument("--manifest", type=Path, default=ROOT / "artifacts/manifests/standard.csv")
    improved = sub.add_parser("train-improved"); improved.add_argument("--config", type=Path, default=ROOT / "configs/improved.yaml"); improved.add_argument("--manifest", type=Path, default=ROOT / "artifacts/manifests/standard.csv"); improved.add_argument("--overwrite", action="store_true")
    sub.add_parser("verify-improved")
    provisional = sub.add_parser("evaluate-provisional"); provisional.add_argument("--dataset-root", type=Path, default=ROOT / "data/raw"); provisional.add_argument("--manifest", type=Path, default=ROOT / "artifacts/manifests/standard.csv"); provisional.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts/runs/improved/C_partial_augmentation.pt"); provisional.add_argument("--config", type=Path, default=ROOT / "configs/improved.yaml"); provisional.add_argument("--overwrite", action="store_true")
    sub.add_parser("verify-provisional")
    robust_diagnosis = sub.add_parser("diagnose-robust"); robust_diagnosis.add_argument("--overwrite", action="store_true")
    robust_prepare = sub.add_parser("prepare-robust"); robust_prepare.add_argument("--config", type=Path, default=ROOT / "configs/robust-v3.yaml"); robust_prepare.add_argument("--overwrite", action="store_true")
    robust_benchmark = sub.add_parser("benchmark-robust"); robust_benchmark.add_argument("--config", type=Path, default=ROOT / "configs/robust-v3.yaml"); robust_benchmark.add_argument("--manifest", type=Path, default=ROOT / "artifacts/manifests/robust-v3.csv")
    robust_train = sub.add_parser("train-robust"); robust_train.add_argument("--config", type=Path, default=ROOT / "configs/robust-v3.yaml"); robust_train.add_argument("--manifest", type=Path, default=ROOT / "artifacts/manifests/robust-v3.csv"); robust_train.add_argument("--overwrite", action="store_true"); robust_train.add_argument("--resume", action="store_true")
    robust_freeze = sub.add_parser("freeze-robust"); robust_freeze.add_argument("--config", type=Path, default=ROOT / "configs/robust-v3.yaml"); robust_freeze.add_argument("--manifest", type=Path, default=ROOT / "artifacts/manifests/robust-v3.csv"); robust_freeze.add_argument("--overwrite", action="store_true")
    robust_audit = sub.add_parser("evaluate-robust-audit"); robust_audit.add_argument("--config", type=Path, default=ROOT / "configs/robust-v3.yaml"); robust_audit.add_argument("--manifest", type=Path, default=ROOT / "artifacts/manifests/robust-v3.csv")
    sub.add_parser("verify-robust")
    sub.add_parser("external-check")
    evaluate_ext = sub.add_parser("evaluate-external")
    evaluate_ext.add_argument("--group-signs-root", type=Path, default=ROOT / ".local/group-signs")
    evaluate_ext.add_argument("--freeze", type=Path, default=ROOT / "artifacts/metrics/robust-v3-freeze.json")
    evaluate_ext.add_argument("--config", type=Path, default=ROOT / "configs/robust-v3.yaml")
    evaluate_ext.add_argument("--overwrite", action="store_true")
    sub.add_parser("verify-external")
    sub.add_parser("verify-published")
    args = parser.parse_args()
    if args.command == "download": download(args.destination)
    elif args.command == "prepare": prepare(args.config, args.fast)
    elif args.command == "train-smoke": print(json.dumps(train_smoke(load_config(args.config), args.output), indent=2))
    elif args.command == "benchmark": benchmark(args.config)
    elif args.command == "train-standard": run_standard(load_config(args.config), args.manifest)
    elif args.command == "train-improved": run_improved(args.config, args.manifest, args.overwrite)
    elif args.command == "verify-improved": verify_improved()
    elif args.command == "evaluate-provisional": evaluate_provisional(args.dataset_root, args.manifest, args.checkpoint, args.config, args.overwrite)
    elif args.command == "verify-provisional": verify_provisional()
    elif args.command == "diagnose-robust": diagnose_robust(args.overwrite)
    elif args.command == "prepare-robust": prepare_robust(args.config, args.overwrite)
    elif args.command == "benchmark-robust": benchmark_robust(args.config, args.manifest)
    elif args.command == "train-robust": resume_robust(args.config, args.manifest) if args.resume else train_robust(args.config, args.manifest, args.overwrite)
    elif args.command == "freeze-robust": freeze_robust(args.config, args.manifest, args.overwrite)
    elif args.command == "evaluate-robust-audit": evaluate_robust_audit(args.config, args.manifest)
    elif args.command == "verify-robust": verify_robust()
    elif args.command == "external-check": external_check()
    elif args.command == "evaluate-external": evaluate_external(args.group_signs_root, args.freeze, args.config, args.overwrite)
    elif args.command == "verify-external": verify_external()
    elif args.command == "verify-published": verify_published()


if __name__ == "__main__": main()
