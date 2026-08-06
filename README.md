# Laboratorio 3 — Reconocimiento de letras ASL

Proyecto reproducible de CC3084 Data Science para clasificar 29 categorías del dataset `grassknoted/asl-alphabet`: A–Z, DELETE, NOTHING y SPACE. Autor identificado: **Luis Fernando Mendoza Alvarez (19644)**. Es un clasificador de letras aisladas, no un traductor completo de ASL.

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
- `standard`: 500 imágenes por clase, 64×64 RGB, tuneo acotado y early stopping; corrida oficial manual.
- `extended`: hasta 800 por clase; opcional y nunca automático.

El diseño incluye CNN compacta, CNN profunda con batch normalization/dropout/global average pooling, MLP con dos variantes previstas y HOG + LinearSVC con búsqueda acotada de `C`. La selección usa macro F1 de validation; test queda sellado hasta la evaluación final. El experimento de augmentation compara la misma CNN y el mismo split, sin flip horizontal.

El preprocesamiento aplica orientación EXIF → RGB → resize 64×64 → tensor → normalización calculada **solo con train**. El manifest conserva ruta, clase, índice de secuencia, metadata y hash perceptual. El split 70/15/15 usa bloques contiguos por clase y orden numérico para reducir leakage entre frames vecinos; se comprueban solapamientos de rutas y hashes.

## Comandos

`just bootstrap`, `data`, `eda`, `train-smoke`, `train-standard`, `evaluate`, `notebook`, `report`, `refresh-results`, `test`, `lint` y `verify`. `refresh-results` escribe resultados publicados intencionalmente. `verify` renderiza y ejecuta en temporales, salvo el smoke determinista, y es idempotente. `train-standard` solo muestra el benchmark/estimación: si supera una hora requiere confirmación explícita.

## Estructura y reproducibilidad

Código autoritativo en `src/asl_recognition/`; configuraciones en `configs/`; pruebas en `tests/`; exploración en `notebooks/`; reporte fuente en `reports/`; artefactos pequeños en `artifacts/`; entregables en `deliverables/`. Cada resultado registra semilla 19644, entorno, versiones, duración, muestra, split y hash del manifest. PyTorch usa algoritmos deterministas cuando están disponibles y advierte si una operación carece de implementación determinista.

## Fotografías propias y privacidad

Coloque archivos sin versionar en `.local/group-signs/<integrante>/<LETRA>_<n>.jpg`, con cinco letras distintas por integrante. Ejecute `uv run asl external-check`. Las originales no se publican automáticamente; se requiere consentimiento explícito para incluir cuadrículas derivadas. No use estas fotos para tuneo. El prototipo puede degradarse por iluminación, fondo, cámara, ángulo, distancia, lateralidad y domain shift.

## Regeneración y entregables

`just refresh-results` actualiza métricas/figuras/HTML/PDF; `just verify` no debe alterar archivos versionados. Los entregables esperados son `deliverables/Laboratorio_3_ASL_Recognition.{html,pdf}`. Hasta ejecutar standard con datos reales, reunir fotos/consentimiento y completar toda verificación, la entrega permanece incompleta.

