set shell := ["bash", "-euo", "pipefail", "-c"]

bootstrap:
    uv sync --frozen

data:
    uv run asl download
    uv run asl prepare --config configs/standard.yaml

eda:
    uv run asl prepare --config configs/standard.yaml

train-smoke:
    uv run asl train-smoke --config configs/smoke.yaml

train-standard:
    uv run asl benchmark --config configs/standard.yaml
    uv run asl train-standard --config configs/standard.yaml --manifest artifacts/manifests/standard.csv

train-improved:
    uv run asl train-improved --config configs/improved.yaml --manifest artifacts/manifests/standard.csv

verify-improved:
    uv run asl verify-improved

evaluate-provisional:
    MPLCONFIGDIR=/tmp/lab3-mpl-cache uv run asl evaluate-provisional

verify-provisional:
    uv run asl verify-provisional

check-external:
    uv run asl external-check

evaluate-external:
    MPLCONFIGDIR=/tmp/lab3-mpl-cache uv run asl evaluate-external

verify-external:
    uv run asl verify-external

diagnose-robust:
    uv run asl diagnose-robust

prepare-robust:
    uv run asl prepare-robust

train-robust:
    uv run asl benchmark-robust
    uv run asl train-robust

freeze-robust:
    uv run asl freeze-robust

evaluate-robust-audit:
    uv run asl evaluate-robust-audit

verify-robust:
    uv run asl verify-robust

evaluate:
    uv run asl verify-published

notebook:
    bash scripts/register_kernel.sh
    uv run jupyter lab notebooks/exploration.ipynb

report:
    mkdir -p /tmp/lab3-report-render
    XDG_CACHE_HOME=/tmp/lab3-quarto-cache TEXMFVAR=/tmp/lab3-tex-cache TEXMFCACHE=/tmp/lab3-tex-cache quarto render reports/lab3-report.qmd --to html --output-dir /tmp/lab3-report-render
    XDG_CACHE_HOME=/tmp/lab3-quarto-cache TEXMFVAR=/tmp/lab3-tex-cache TEXMFCACHE=/tmp/lab3-tex-cache quarto render reports/lab3-report.qmd --to pdf --output-dir /tmp/lab3-report-render
    cp /tmp/lab3-report-render/lab3-report.html deliverables/Laboratorio_3_ASL_Recognition.html
    cp /tmp/lab3-report-render/lab3-report.pdf deliverables/Laboratorio_3_ASL_Recognition.pdf

refresh-results: train-smoke
    uv run asl prepare --config configs/standard.yaml
    just report

test:
    uv run pytest -q

lint:
    uv run ruff check .
    uv run mypy src
    shellcheck scripts/*.sh

verify:
    bash scripts/verify.sh
