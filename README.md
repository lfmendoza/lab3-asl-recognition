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
- `standard`: 500 imágenes por clase, 64×64 RGB, tuneo acotado y early stopping; corrida oficial ejecutada con `just train-standard`.
- `extended`: hasta 800 por clase; opcional y nunca automático.
- `improved`: MobileNetV3-Small ImageNet a 128×128; cabeza congelada y fine-tuning parcial controlado sobre el manifest standard inmutable.

El diseño incluye CNN compacta, CNN profunda con batch normalization/dropout/global average pooling, MLP con dos variantes previstas y HOG + LinearSVC con búsqueda acotada de `C`. La selección usa macro F1 de validation; test queda sellado hasta la evaluación final. El experimento de augmentation compara la misma CNN y el mismo split, sin flip horizontal.

El preprocesamiento aplica orientación EXIF → RGB → resize 64×64 → tensor → normalización calculada **solo con train**. El manifest conserva ruta, clase, índice de secuencia, metadata y hash perceptual. El split 70/15/15 usa bloques contiguos por clase y orden numérico para reducir leakage entre frames vecinos; se comprueban solapamientos de rutas y hashes.

## Comandos

`just bootstrap`, `data`, `eda`, `train-smoke`, `train-standard`, `train-improved`, `verify-improved`, `evaluate-provisional`, `verify-provisional`, `evaluate-external`, `evaluate`, `notebook`, `report`, `refresh-results`, `test`, `lint` y `verify`. El ensayo provisional usa cinco imágenes Kaggle fuera del manifest standard solamente para comprobar inferencia; no entrena ni sustituye fotografías propias. `evaluate-external` conserva un carril separado para las fotografías futuras. `refresh-results` escribe resultados publicados intencionalmente. `verify` renderiza y ejecuta en temporales y es idempotente. Los entrenamientos standard/improved nunca se usan en CI. `train-improved` y `evaluate-provisional` se niegan a sobrescribir resultados sin `--overwrite` explícito en el CLI.

## Estructura y reproducibilidad

Código autoritativo en `src/asl_recognition/`; configuraciones en `configs/`; pruebas en `tests/`; exploración en `notebooks/`; reporte fuente en `reports/`; artefactos pequeños en `artifacts/`; entregables en `deliverables/`. Cada resultado registra semilla 19644, entorno, versiones, duración, muestra, split y hash del manifest. PyTorch usa algoritmos deterministas cuando están disponibles y advierte si una operación carece de implementación determinista.

## Fotografías propias y privacidad

Coloque archivos sin versionar en `.local/group-signs/<integrante>/<LETRA>_<n>.jpg`, con cinco letras distintas por integrante. Ejecute `uv run asl external-check`. Las originales no se publican automáticamente; se requiere consentimiento explícito para incluir cuadrículas derivadas. No use estas fotos para tuneo. El prototipo puede degradarse por iluminación, fondo, cámara, ángulo, distancia, lateralidad y domain shift.

## Regeneración y entregables

`just refresh-results` actualiza manifest/smoke/HTML/PDF a partir de los resultados existentes; `just verify` no debe alterar archivos versionados. Los entregables esperados son `deliverables/Laboratorio_3_ASL_Recognition.{html,pdf}`. Standard v1 tardó 1,291.64 s CPU y seleccionó HOG + LinearSVC (macro F1 test 0.3237). Improved v2 tardó 400.69 s, seleccionó MobileNetV3-Small con fine-tuning parcial y augmentation exclusivamente por validation, y obtuvo macro F1 test 0.3798. La entrega permanece incompleta hasta reunir fotos/consentimiento y confirmar integrantes/contribuciones.
