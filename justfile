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

evaluate-external:
    uv run asl external-check

evaluate:
    uv run asl verify-published

notebook:
    bash scripts/register_kernel.sh
    uv run jupyter lab notebooks/exploration.ipynb

report:
    XDG_CACHE_HOME=/tmp/lab3-quarto-cache TEXMFVAR=/tmp/lab3-tex-cache TEXMFCACHE=/tmp/lab3-tex-cache quarto render reports/lab3-report.qmd --to html --output-dir ../deliverables
    XDG_CACHE_HOME=/tmp/lab3-quarto-cache TEXMFVAR=/tmp/lab3-tex-cache TEXMFCACHE=/tmp/lab3-tex-cache quarto render reports/lab3-report.qmd --to pdf --output-dir ../deliverables
    cp deliverables/lab3-report.html deliverables/Laboratorio_3_ASL_Recognition.html
    cp deliverables/lab3-report.pdf deliverables/Laboratorio_3_ASL_Recognition.pdf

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
