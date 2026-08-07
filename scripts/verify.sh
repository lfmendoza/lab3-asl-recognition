#!/usr/bin/env bash
set -euo pipefail
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
uv run ruff check .
uv run mypy src
uv run pytest -q
uv run asl train-smoke --config configs/smoke.yaml --output "$tmp_dir/smoke.json" >/dev/null
uv run asl verify-published
uv run asl verify-improved
uv run asl verify-provisional
uv run asl verify-robust
uv run jupyter execute notebooks/exploration.ipynb --kernel_name python3 --output "$tmp_dir/exploration.ipynb"
XDG_CACHE_HOME="$tmp_dir/quarto" TEXMFVAR="$tmp_dir/tex" TEXMFCACHE="$tmp_dir/tex" quarto render reports/lab3-report.qmd --to html --output-dir "$tmp_dir/html"
XDG_CACHE_HOME="$tmp_dir/quarto" TEXMFVAR="$tmp_dir/tex" TEXMFCACHE="$tmp_dir/tex" quarto render reports/lab3-report.qmd --to pdf --output-dir "$tmp_dir/pdf"
bash scripts/check_secrets.sh
git diff --check
