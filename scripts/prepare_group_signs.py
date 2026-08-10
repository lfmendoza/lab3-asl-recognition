#!/usr/bin/env python3
"""Prepara y valida las fotografías propias del Ejercicio 8 sin depender del entorno de uv.

Convierte archivos HEIC de iPhone a JPEG con `sips` (macOS) y reporta qué le falta a
cada integrante para satisfacer `asl_recognition.external.validate_external_requirements`:
nombres `<LETRA>_<n>.jpg` y al menos cinco letras distintas por persona.

Uso: python3 scripts/prepare_group_signs.py [ruta-a-group-signs]
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = ROOT / ".local/group-signs"
MINIMUM_LETTERS = 5
PATTERN = re.compile(r"^(?:[A-Za-z]|DELETE|NOTHING|SPACE)_(\d+)\.(?:jpe?g|png)$", re.IGNORECASE)
DYNAMIC = {"J", "Z"}


def convert_heic(folder: Path) -> list[str]:
    """Convierte HEIC a JPEG conservando el nombre base; devuelve las notas para el reporte."""
    candidates = [path for path in sorted(folder.iterdir()) if path.suffix.lower() == ".heic"]
    if not candidates:
        return []
    if shutil.which("sips") is None:
        return [f"{len(candidates)} archivo(s) HEIC sin convertir: `sips` no está disponible"]
    notes = []
    for path in candidates:
        target = path.with_suffix(".jpg")
        result = subprocess.run(
            ["sips", "-s", "format", "jpeg", str(path), "--out", str(target)],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            path.unlink()
            notes.append(f"convertido {path.name} -> {target.name}")
        else:
            notes.append(f"falló la conversión de {path.name}: {result.stderr.strip()}")
    return notes


def inspect(folder: Path) -> tuple[set[str], list[str]]:
    """Devuelve las letras válidas encontradas y los problemas detectados en la carpeta."""
    letters: set[str] = set()
    problems: list[str] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        match = PATTERN.match(path.name)
        if not match:
            problems.append(f"nombre inválido: {path.name} (se espera <LETRA>_<n>.jpg)")
            continue
        letter = path.name.split("_")[0].upper()
        letters.add(letter)
        if letter in DYNAMIC:
            problems.append(f"{path.name}: {letter} es una seña dinámica y no es evaluable en un solo fotograma")
    return letters, problems


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    if not root.exists():
        print(f"No existe {root}. Crea una carpeta por integrante y copia ahí sus fotos.")
        return 1

    members = [path for path in sorted(root.iterdir()) if path.is_dir()]
    if not members:
        print(f"{root} no tiene carpetas de integrantes todavía.")
        return 1

    ready = True
    for member in members:
        for note in convert_heic(member):
            print(f"[{member.name}] {note}")
        letters, problems = inspect(member)
        missing = MINIMUM_LETTERS - len(letters)
        status = "OK" if not problems and missing <= 0 else "PENDIENTE"
        listed = ", ".join(sorted(letters)) if letters else "ninguna"
        print(f"[{member.name}] {status} — {len(letters)} letra(s) distinta(s): {listed}")
        for problem in problems:
            print(f"[{member.name}]   - {problem}")
        if missing > 0:
            print(f"[{member.name}]   - faltan {missing} letra(s) distinta(s) para llegar al mínimo de {MINIMUM_LETTERS}")
        ready = ready and status == "OK"

    print()
    if ready:
        print("Todo listo. En la máquina que conserva el checkpoint: just check-external && just evaluate-external")
        return 0
    print("Todavía faltan fotografías o correcciones de nombre. Ver docs/guia-fotos-ejercicio-8.md")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
