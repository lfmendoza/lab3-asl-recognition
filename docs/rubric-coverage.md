# Matriz de cobertura de rúbrica

Este documento mapea cada sección de la rúbrica del Laboratorio 3 (100 puntos totales) contra la evidencia computacional publicada en el repositorio y contra los pendientes que quedan abiertos antes de la entrega final del 09/08/2026 23:59. Es un documento de seguimiento interno, no parte del informe académico entregable.

| Rúbrica | Puntos | Evidencia publicada | Pendiente |
|---|---:|---|---|
| Análisis exploratorio | 25 | 87,000 imágenes fuente validadas sin corrupción; ejemplos de al menos cinco letras con variabilidad intraclase; distribución de clases balanceada; identificación explicada de letras visualmente similares (M/N/S, U/V/R); construcción documentada y verificada del split train/validation/test sin fuga de rutas ni hashes exactos | Ninguno computacional |
| Preprocesamiento | 10 | Orden fijo EXIF → RGB → resize 64×64 → tensor → normalización calculada exclusivamente sobre train; justificación de la submuestra (500 img/clase) y de la resolución elegida | Ninguno computacional |
| Modelos CNN | 20 | Dos arquitecturas convolucionales (compacta y profunda), 4 configuraciones evaluadas por arquitectura, selección por macro F1 de validación, reentrenamiento con early stopping y curvas publicadas | Ninguno computacional |
| Red totalmente conectada | 10 | MLP con dos configuraciones de capa oculta evaluadas, comparación explícita de efectividad frente a ambas CNN | Ninguno computacional |
| Otro algoritmo | 15 | HOG + LinearSVC, 4 configuraciones evaluadas, justificación explícita de la selección del algoritmo, discusión de efectividad | Ninguno computacional |
| Comparación, pruebas propias y accesibilidad | 20 | Comparación de los cinco modelos de standard v1 con tabla y figuras; experimento controlado de augmentation con discusión de flip horizontal; mejora controlada v2 y protocolo independiente robust-v3 con auditoría sellada; análisis de errores; reflexión de accesibilidad y sesgo con recomendaciones concretas | **Pruebas con señas propias del grupo (Ejercicio 8): el pipeline de evaluación (`asl evaluate-external`) está implementado y probado, pero no existen fotografías reales capturadas todavía** |

## Estado general al 2026-08-07

Standard v1, improved v2 y robust-v3 son reproducibles de extremo a extremo, con manifest, configuración congelada y evaluación final documentados y verificables por hash en `artifacts/metrics/`. El único punto de la rúbrica con evidencia computacional pendiente es la sección de pruebas con señas propias dentro del criterio de Comparación/accesibilidad (20 puntos): requiere fotografías reales de manos de los integrantes del grupo, actualmente ausentes de `.local/group-signs/`. Ver [contribution-plan.md](contribution-plan.md) para el estado de integrantes y atribución de contribuciones, otro requisito explícito de la guía del laboratorio ("la evaluación de cada integrante será de acuerdo con sus contribuciones... es necesario versionar").
