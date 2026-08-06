#!/usr/bin/env bash
set -euo pipefail
if rg -n --hidden --glob '!.git/**' --glob '!.local/**' --glob '!uv.lock' '(KAGGLE_API_TOKEN\s*=\s*[^$]|-----BEGIN (RSA |OPENSSH )?PRIVATE KEY-----|kaggle\.json)' .; then
  echo "Potential secret or forbidden credential reference found" >&2
  exit 1
fi

