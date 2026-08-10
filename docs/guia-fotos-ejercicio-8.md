# Guía de captura de señas propias (Ejercicio 8)

El Ejercicio 8 exige probar el mejor modelo con **fotografías de señas hechas a mano por los integrantes del grupo**, con un mínimo de **cinco letras distintas por integrante**. Estas fotografías deben ser tomadas por las personas del grupo: son la única evidencia del laboratorio que mide *domain shift* real —mano, cámara, iluminación y fondo distintos a los del dataset de Kaggle—, de modo que imágenes de terceros o descargadas de internet no cumplen el ejercicio ni son admisibles como trabajo propio.

## Dónde van los archivos

```
.local/group-signs/
├── pablo/
│   ├── A_1.jpg
│   ├── C_1.jpg
│   └── ...
└── luis/
    ├── A_1.jpg
    └── ...
```

`.local/` está en `.gitignore`: las fotografías originales **nunca se versionan ni se publican**. Solo la cuadrícula derivada (imagen con la predicción sobreimpresa) se incluye en el informe, y únicamente con el consentimiento explícito de cada persona fotografiada.

El validador exige el nombre exacto `<LETRA>_<n>.jpg`: letra en mayúscula, guion bajo, número consecutivo. Extensiones aceptadas: `.jpg`, `.jpeg`, `.png`. **`.HEIC` no se acepta** — si usas iPhone, el script de preparación lo convierte por ti.

## Qué letras tomar

El mínimo son 5 letras distintas por persona, pero **se recomiendan 8**, elegidas a partir del desempeño real del modelo en la auditoría de robust-v3 (`artifacts/metrics/robust-v3-per-class.csv`). Así la discusión del informe puede contrastar si las debilidades medidas en Kaggle se reproducen en fotos reales:

| Letra | F1 en auditoría | Por qué incluirla |
|---|---:|---|
| O | 1.000 | Control: si falla aquí, el problema es de captura, no de la letra |
| Y | 1.000 | Muy distinguible, pulgar y meñique extendidos |
| C | 0.997 | Forma abierta, robusta al ángulo |
| L | 0.994 | Ángulo recto inconfundible |
| K | 0.994 | Fuerte pese a ser de dos dedos |
| U | 0.810 | Se confunde con V y R — caso de estrés |
| R | 0.725 | Dedos cruzados, segunda peor clase |
| X | 0.521 | **La peor clase del modelo**; el dedo doblado se pierde a baja resolución |

**No fotografíes J ni Z.** Ambas requieren movimiento para articularse en ASL y este es un clasificador de un solo fotograma; no pueden evaluarse de forma lingüísticamente válida.

Si los dos integrantes toman las mismas 8 letras, se puede comparar el desempeño entre personas —manos y cámaras distintas— que es justo lo que el ejercicio quiere discutir.

## Cómo tomarlas

El modelo fue entrenado con el dataset de Kaggle, cuyas imágenes son primeros planos de la mano llenando el encuadre, sobre fondo cercano y con luz de interior. Acercarse a esas condiciones no es "hacer trampa": es reproducir el dominio de entrenamiento para que la comparación sea informativa. Las desviaciones que queden son precisamente el *domain shift* que hay que discutir.

- **Encuadre:** la mano debe llenar el cuadro. Foto cuadrada o cercana a cuadrada; el preprocesamiento hace `Resize` + `CenterCrop` a 224×224, así que lo que quede fuera del centro se pierde.
- **Fondo:** liso y sin manos, caras ni texto de por medio (una pared clara sirve).
- **Luz:** difusa y frontal. Evita contraluz y sombras duras sobre los dedos.
- **Orientación:** palma hacia la cámara, mano vertical, como en el dataset.
- **Mano:** usa la derecha. El dataset es casi exclusivamente de mano derecha y el entrenamiento **no usó flip horizontal** —espejear una seña puede cambiar su significado—, así que una mano izquierda es un caso fuera de dominio.
- **Enfoque:** que los dedos estén nítidos. El desenfoque destruye justo el detalle que separa M/N/S y U/V/R.

Toma las 8 de corrido, en el mismo lugar y con la misma luz, y renómbralas al pasarlas a la carpeta.

## Preparar y validar

Desde la raíz del repositorio, con las fotos ya copiadas a `.local/group-signs/<integrante>/`:

```bash
python3 scripts/prepare_group_signs.py
```

Convierte cualquier `.HEIC` a `.jpg` (usa `sips`, incluido en macOS), reporta nombres inválidos y avisa a quién le faltan letras. No necesita el entorno de `uv`, así que corre en cualquier máquina del grupo.

## Ejecutar la evaluación

La evaluación final requiere el checkpoint congelado `artifacts/runs/robust-v3/F_refined_winner.pt`, que está excluido del versionado y solo existe en la máquina donde se entrenó el modelo. En esa máquina:

```bash
just check-external && just evaluate-external
```

Publica `artifacts/metrics/external-{predictions.csv,summary.json}` y `reports/figures/external-signs.png`. Después se completa la sección "Fotografías propias del grupo (Ejercicio 8)" del informe y se regeneran los entregables con `just report`.

Estas fotografías se usan **una sola vez, para evaluar**. Nunca para reentrenar, ajustar hiperparámetros ni reseleccionar el modelo ganador.
