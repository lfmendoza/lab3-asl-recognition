# Matriz de cobertura

Robust-v3 añade diagnóstico de secuencias, manifest agrupado independiente, 64,757 imágenes, transferencia progresiva a 224×224, successive halving, freeze con hashes, único audit, calibración e intervalos bootstrap. Standard v1, improved v2, robust-v3, ensayo provisional y evaluación externa pendiente permanecen separados.

| Rúbrica | Implementación | Evidencia pendiente |
|---|---|---|
| EDA (25) | 87,000 archivos validados; distribución, ejemplos, variabilidad, brillo y similitudes visuales publicados | Ninguno computacional |
| Preprocesamiento (10) | EXIF, RGB, 64×64, tensor y estadísticas reales solo de train | Ninguno computacional |
| CNN (20) | Cuatro variantes por CNN, reentrenamiento, early stopping y curvas reales | Ninguno computacional |
| Fully connected (10) | Dos configuraciones MLP y evaluación final | Ninguno computacional |
| Otro algoritmo (15) | Cuatro HOG + LinearSVC; selección por macro F1 de validation | Ninguno computacional |
| Comparación/accesibilidad (20) | Métricas test, matriz, errores, augmentation y discusión | Fotografías/consentimiento e integrantes |
