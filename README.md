# Laboratorio 3 — Reconocimiento de letras ASL

Proyecto reproducible de CC3084 Data Science para clasificar 29 categorías del dataset `grassknoted/asl-alphabet`: A–Z, DELETE, NOTHING y SPACE. Autor identificado: **Luis Fernando Mendoza Alvarez (19644) y Pablo Cabrera (231156)**. Es un clasificador de letras aisladas, no un traductor completo de ASL.

## Inicio rápido

Requiere Ubuntu 24.04/WSL2, Python 3.13, `uv`, `just`, Quarto y una distribución TeX.

```bash
just bootstrap
just data
just train-smoke
just verify
```

`just data` usa Kaggle API y el token moderno externo en `~/.kaggle/access_token` o `KAGGLE_API_TOKEN`; nunca lo copia ni imprime. Descarga exclusivamente `grassknoted/asl-alphabet`. Si los datos ya existen en `data/raw`, no vuelve a descargarlos. Los 87,000 archivos y derivados pesados están ignorados.

## Perfiles y arquitectura

- `smoke`: 8 muestras sintéticas por clase, una época; pruebas/CI, no evidencia académica.
- `standard`: 500 imágenes por clase, 64×64 RGB, tuneo acotado y early stopping; corrida oficial ejecutada con `just train-standard`.
- `extended`: hasta 800 por clase; opcional y nunca automático.
- `improved`: MobileNetV3-Small ImageNet a 128×128; cabeza congelada y fine-tuning parcial controlado sobre el manifest standard inmutable.

El diseño incluye CNN compacta, CNN profunda con batch normalization/dropout/global average pooling, MLP con dos variantes previstas y HOG + LinearSVC con búsqueda acotada de `C`. La selección usa macro F1 de validation; test queda sellado hasta la evaluación final. El experimento de augmentation compara la misma CNN y el mismo split, sin flip horizontal.

El preprocesamiento aplica orientación EXIF → RGB → resize 64×64 → tensor → normalización calculada **solo con train**. El manifest conserva ruta, clase, índice de secuencia, metadata y hash perceptual. El split 70/15/15 usa bloques contiguos por clase y orden numérico para reducir leakage entre frames vecinos; se comprueban solapamientos de rutas y hashes.

## Comandos

`just bootstrap`, `data`, `eda`, `train-smoke`, `train-standard`, `train-improved`, `diagnose-robust`, `prepare-robust`, `train-robust`, `freeze-robust`, `evaluate-robust-audit`, `verify-robust`, `evaluate-provisional`, `verify-provisional`, `check-external`, `evaluate-external`, `verify-external`, `evaluate`, `notebook`, `report`, `refresh-results`, `test`, `lint` y `verify`. Robust-v3 mantiene un manifest agrupado independiente, entrena solo con train/validation y exige freeze/hash antes del único acceso audit. El ensayo provisional no sustituye fotografías propias. `verify` es idempotente; CI no entrena robust-v3 ni requiere checkpoints ignorados. Los comandos mutables se niegan a sobrescribir resultados sin una opción explícita.

## Estructura y reproducibilidad

Código autoritativo en `src/asl_recognition/`; configuraciones en `configs/`; pruebas en `tests/`; exploración en `notebooks/`; reporte fuente en `reports/`; artefactos pequeños en `artifacts/`; entregables en `deliverables/`. Cada resultado registra semilla 19644, entorno, versiones, duración, muestra, split y hash del manifest. PyTorch usa algoritmos deterministas cuando están disponibles y advierte si una operación carece de implementación determinista.

## Fotografías propias y privacidad

Coloque archivos sin versionar en `.local/group-signs/<integrante>/<LETRA>_<n>.jpg`, con cinco letras distintas por integrante; el protocolo de captura está en [docs/guia-fotos-ejercicio-8.md](docs/guia-fotos-ejercicio-8.md). `python3 scripts/prepare_group_signs.py` valida la estructura sin depender del entorno de `uv` y convierte HEIC a JPEG. Ejecute `just check-external` para validar la estructura y luego `just evaluate-external` para puntuar esas fotografías con el modelo congelado robust-v3 (verifica el SHA-256 del checkpoint antes de inferir). El resultado se publica en `artifacts/metrics/external-{predictions.csv,summary.json}` y `reports/figures/external-signs.png`; las imágenes originales permanecen sin versionar y se requiere consentimiento explícito para incluir cuadrículas derivadas. Esta evaluación nunca se usa para tuneo ni selección de modelos. El prototipo puede degradarse por iluminación, fondo, cámara, ángulo, distancia, lateralidad y domain shift.

## Regeneración y entregables

`just refresh-results` actualiza resultados intencionalmente; `just verify` no altera artefactos publicados. Los únicos entregables canónicos son `deliverables/Laboratorio_3_ASL_Recognition.{html,pdf}`. Standard v1 obtuvo macro F1 test 0.3237; improved v2 obtuvo 0.3798 sobre su test histórico. Robust-v3 usa 43,500/11,600/9,657 imágenes train/validation/audit agrupadas y obtuvo macro F1 validation 0.9891 y audit 0.9304 en su único acceso. Los protocolos no son directamente intercambiables ni prueban generalización a fotografías reales. El Ejercicio 8 cuenta con protocolo de captura y ocho fotografías propias validadas de un integrante; falta ejecutar `just evaluate-external`, bloqueado porque el checkpoint congelado no está versionado y la verificación de SHA-256 impide sustituirlo por un modelo reentrenado.
