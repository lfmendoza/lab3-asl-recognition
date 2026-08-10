# Matriz de cobertura de rúbrica

Este documento mapea cada sección de la rúbrica del Laboratorio 3 (100 puntos totales) contra la evidencia computacional publicada en el repositorio y contra los pendientes que quedan abiertos antes de la entrega final del 09/08/2026 23:59. Es un documento de seguimiento interno, no parte del informe académico entregable.

| Rúbrica | Puntos | Evidencia publicada | Pendiente |
|---|---:|---|---|
| Análisis exploratorio | 25 | 87,000 imágenes fuente validadas sin corrupción; ejemplos de al menos cinco letras con variabilidad intraclase; distribución de clases balanceada; identificación explicada de letras visualmente similares (M/N/S, U/V/R); construcción documentada y verificada del split train/validation/test sin fuga de rutas ni hashes exactos | Ninguno computacional |
| Preprocesamiento | 10 | Orden fijo EXIF → RGB → resize 64×64 → tensor → normalización calculada exclusivamente sobre train; justificación de la submuestra (500 img/clase) y de la resolución elegida | Ninguno computacional |
| Modelos CNN | 20 | Dos arquitecturas convolucionales (compacta y profunda), 4 configuraciones evaluadas por arquitectura, selección por macro F1 de validación, reentrenamiento con early stopping y curvas publicadas | Ninguno computacional |
| Red totalmente conectada | 10 | MLP con dos configuraciones de capa oculta evaluadas, comparación explícita de efectividad frente a ambas CNN | Ninguno computacional |
| Otro algoritmo | 15 | HOG + LinearSVC, 4 configuraciones evaluadas, justificación explícita de la selección del algoritmo, discusión de efectividad | Ninguno computacional |
| Comparación, pruebas propias y accesibilidad | 20 | Comparación de los cinco modelos de standard v1 con tabla y figuras; experimento controlado de augmentation con discusión de flip horizontal; mejora controlada v2 y protocolo independiente robust-v3 con auditoría sellada; análisis de errores; reflexión de accesibilidad y sesgo con recomendaciones concretas | **Ejercicio 8: ocho fotografías propias capturadas y validadas (un integrante), protocolo de captura documentado; falta ejecutar la inferencia, bloqueada por indisponibilidad del checkpoint congelado** |

## Estado general al 2026-08-09 (día de entrega)

Standard v1, improved v2 y robust-v3 son reproducibles de extremo a extremo, con manifest, configuración congelada y evaluación final documentados y verificables por hash en `artifacts/metrics/`.

El único punto con evidencia computacional pendiente sigue siendo el Ejercicio 8, dentro del criterio de Comparación/accesibilidad (20 puntos), pero su estado cambió: `.local/group-signs/pablo/` contiene ocho fotografías propias validadas —O, Y, C, L, K, V, R y X, seleccionadas por su F1 en la auditoría de robust-v3 para combinar controles y casos de estrés— y el protocolo de captura quedó documentado en [guia-fotos-ejercicio-8.md](guia-fotos-ejercicio-8.md). Falta ejecutar `just evaluate-external`, bloqueado porque el checkpoint congelado `artifacts/runs/robust-v3/F_refined_winner.pt` no está versionado y reside solo en la máquina de entrenamiento; la verificación de SHA-256 del protocolo impide sustituirlo por un modelo reentrenado.

Conviene notar que el texto del criterio de rúbrica pide "más de 5 pruebas con señas manuscritas hechas por los integrantes del grupo": las ocho fotografías reunidas satisfacen ese umbral, aunque el enunciado del Ejercicio 8 pide además cinco letras distintas *por integrante* y solo un integrante aportó fotografías dentro de la ventana de entrega.

El requisito de versionado de contribuciones queda cubierto: ambos integrantes tienen commits verificables. Ver [contribution-plan.md](contribution-plan.md).
