# Plan de contribuciones

La guía del laboratorio establece explícitamente que "la evaluación de cada integrante del grupo será de acuerdo con sus contribuciones al trabajo grupal, es necesario versionar". Este documento registra únicamente contribuciones respaldadas por commits reales en el historial de Git de este repositorio; no atribuye autoría que no esté verificada.

## Integrantes confirmados

| Integrante | Carnet | Identidad de Git | Área de contribución | Evidencia |
|---|---|---|---|---|
| Luis Fernando Mendoza Alvarez | 19644 | `Fernando Mendoza <23531406+lfmendoza@users.noreply.github.com>` | EDA, preprocesamiento, modelos (CNN compacta y profunda, MLP, HOG+SVM), transferencia de aprendizaje (improved v2), protocolo robust-v3, evaluación, informe, pipeline de fotografías propias, CI | Commits `6dbc271`, `98c8130`, `63f2246`, `12e5543`, `dc7f2b7`, `1d37411` |
| Pablo Cabrera | 231156 | `Pablo Cabrera <pabyiart28@gmail.com>` | Cierre del Ejercicio 8 (protocolo de captura de señas propias y ejecución de la evaluación externa), plan de contribuciones y trazabilidad de autoría, revisión de cobertura de rúbrica | Commits a partir de `2026-08-09`; ver `git log --author="Pablo Cabrera"` |

## Estado al 2026-08-09 (día de entrega)

La evidencia computacional de los ejercicios 1–7, 9 y 10 está completa, publicada y verificable por hash en `artifacts/metrics/`. El único ejercicio sin evidencia empírica es el **8**: el módulo de evaluación (`asl_recognition.external`, expuesto como `just check-external` / `just evaluate-external`) está implementado y cubierto por pruebas, pero `.local/group-signs/` no contiene todavía fotografías reales.

### Pendientes de cierre

1. **Fotografías propias.** Cada integrante aporta un mínimo de cinco letras distintas en `.local/group-signs/<integrante>/<LETRA>_<n>.jpg`, con consentimiento explícito para publicar las cuadrículas derivadas —no las fotografías originales— en el informe. Las imágenes permanecen sin versionar (`.local/` está en `.gitignore`).
2. **Ejecución de la evaluación externa.** El checkpoint congelado `artifacts/runs/robust-v3/F_refined_winner.pt` está excluido del versionado, por lo que la evaluación se ejecuta en el entorno que conserva ese archivo y valida su SHA-256 contra `artifacts/metrics/robust-v3-freeze.json`. Estas fotografías no se usan en ningún caso para reentrenar, ajustar hiperparámetros ni reseleccionar el modelo.
3. **Actualización del informe.** Tras la evaluación, completar la sección "Fotografías propias del grupo (Ejercicio 8)" de `reports/lab3-report.qmd` y la celda correspondiente del notebook, y regenerar los entregables con `just report`.

Este documento se actualiza conforme se acumulan commits; no se registra ninguna contribución que carezca de un commit que la respalde.
