# EP3 · Técnicas Avanzadas de Machine Learning I

## Clasificación de personajes de Los Simpson

**Duoc UC · TLY1102 · Sección 001D**

**Cuaderno** [EP3 ejecutada](notebooks/EP3_TLY1102_CNN_Simpsons_final.ipynb) · [Abrir en Google Colab](https://colab.research.google.com/github/colapso05/ep2-tly1102-cnn-simpsons/blob/main/notebooks/EP3_TLY1102_CNN_Simpsons_final.ipynb)

## Problema y objetivos

Una plataforma audiovisual necesita etiquetar fotogramas para alimentar su catálogo y buscador. El modelo clasifica 18 personajes y deriva imágenes de baja confianza a revisión humana. El objetivo técnico es comparar una MLP optimizada y una CNN con el mismo conjunto de datos, elegir por F1 macro de validación y auditar el resultado.

| KPI | Meta | Resultado en prueba |
|---|---:|---:|
| Accuracy global | ≥ 85% | 93,82% |
| F1 macro | ≥ 0,85 | 0,9375 |
| Acierto entre las imágenes aceptadas | ≥ 99% | 97,01% |
| Cobertura automática | ≥ 90% | 93,93% |

El umbral **0,600** se eligió en validación. Ningún umbral alcanzó ambas metas en validación. Se tomó el de mayor acierto entre los que cubrían al menos el 90%.

## Datos y preparación

El proyecto continúa la CNN de EP2 sobre las mismas 18 clases. En EP1 se trabajó con letras de lengua de señas. Para comparar arquitecturas se ajustó una MLP nueva sobre el mismo problema de Los Simpson. La fuente es el [dataset de Alexandre Attia](https://www.kaggle.com/datasets/alexattia/the-simpsons-characters-dataset).

El EDA registró los tamaños originales, las imágenes ilegibles y el desbalanceo de **6,27×**. Se mantienen tres canales RGB y se redimensiona a **64 × 64**. La normalización 0–1 vive dentro de cada modelo. La partición estratificada quedó en **15.193 entrenamiento, 3.799 validación y 890 prueba**. El conteo de coincidencias exactas entre desarrollo y prueba fue **0**.

## Metodología CRISP-DM y pipeline

| Fase | Aplicación |
|---|---|
| Comprensión del negocio | Etiquetado de fotogramas, métricas de clasificación y metas de cobertura con revisión humana. |
| Comprensión de datos | Fuente, 18 clases, soporte, calidad y resolución original. |
| Preparación de datos | RGB a 64 × 64, deduplicación exacta y separación estratificada de desarrollo. |
| Modelado | Dos arquitecturas, barrido por ejes, regularización, selección y reentrenamiento en los mismos datos. |
| Evaluación | F1 macro en validación para selección y comparación en prueba con métricas, matrices y auditoría. |
| Operación propuesta | Umbral seleccionado en validación, revisión humana y futura evaluación por episodio. |

Se probaron nueve variantes en total con 4.000 imágenes de entrenamiento, 1.200 de validación y cinco épocas como máximo. Cada variante cambia un factor de su referencia. Las dos configuraciones seleccionadas se entrenaron con toda la partición de entrenamiento, el mismo lote de 128 y un máximo de 20 épocas con parada temprana. [Tabla del barrido](data/ep3_resultados/busqueda.csv)

## Resultados y selección

| Modelo | F1 macro val. | Accuracy test | Precision macro | Recall macro | F1 macro test | ROC-AUC OvR | Tiempo | Épocas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0,5758 | 74,61% | 0,7787 | 0,7461 | 0,7497 | 0,9724 | 19,35 s | 20 |
| CNN | 0,8735 | 93,82% | 0,9415 | 0,9381 | 0,9375 | 0,9977 | 55,64 s | 20 |

**CNN final.** Tres bloques (32, 64 y 128 filtros), dropout 0,40, Batch Normalization desactivada, aumento activo y Adam con tasa 0,0010. **MLP final.** Capas densas de 256 y 128 unidades, dropout 0,15 y Adam con tasa 0,0010.

Se recomienda **CNN** porque obtuvo el mayor F1 macro en validación. La diferencia CNN menos MLP en F1 macro de prueba fue de **18,79 puntos porcentuales**. La tabla registra el tiempo de cada entrenamiento en el mismo entorno. Las curvas del cuaderno sitúan la época elegida respecto de las pérdidas de entrenamiento y validación.

La matriz de confusión identifica los pares difíciles y la auditoría usa soporte de **entrenamiento**. La diferencia de recall medio de clases de menor frente a mayor soporte es **-1,58 puntos porcentuales**. Se compara confianza media con acierto por intervalo. La oclusión se aplica a ambas arquitecturas en los mismos 24 casos y Grad-CAM complementa el análisis de la CNN. Un mapa de sensibilidad por sí solo no demuestra que se use al personaje en vez del fondo. [Auditoría por clase](data/ep3_resultados/auditoria_clases.csv) · [Explicabilidad](data/ep3_resultados/explicabilidad.csv)

## Reproducir en Colab

1. [Abre el notebook de EP3](https://colab.research.google.com/github/colapso05/ep2-tly1102-cnn-simpsons/blob/main/notebooks/EP3_TLY1102_CNN_Simpsons_final.ipynb).
2. Selecciona **Entorno de ejecución → Cambiar tipo → GPU** si está disponible.
3. Usa **Ejecutar todo**. La primera ejecución descarga el ZIP público y extrae las clases necesarias. El pipeline genera las tablas de nuevo desde las imágenes.

Si Kaggle no está disponible, descarga el ZIP de la [ficha oficial del dataset](https://www.kaggle.com/datasets/alexattia/the-simpsons-characters-dataset) y colócalo como `data/raw/simpsons-kaggle.zip` en el espacio del runtime. También se aceptan las carpetas `data/raw/simpsons/` y `data/raw/simpsons_testset/` del material del curso. En local se puede indicar esa carpeta con la variable `SIMPSONS_RAW_DIR`. Para una instalación local usa `pip install -r requirements.txt` y ejecuta el notebook con un kernel de Python.

La corrida guardada se hizo en **Google Colab con GPU T4, TensorFlow 2.21.0 y Keras 3.13.2**. Las métricas pueden variar con la versión de las librerías y el hardware. Los fotogramas se obtienen de su fuente pública. El repositorio guarda las tablas, las figuras y los dos modelos listos para inferencia. Los modelos reciben imágenes RGB de 64 × 64 con píxeles de 0 a 255 e incluyen la normalización. El orden de salida está definido por `CLASES` en el cuaderno.

| Ruta | Contenido |
|---|---|
| `notebooks/EP3_TLY1102_CNN_Simpsons_final.ipynb` | Notebook final con código, resultados y conclusiones. |
| `data/ep3_resultados/` | Comparación, barrido, auditoría, XAI y resumen de la corrida. |
| `models/ep3_cnn.keras` y `models/ep3_mlp.keras` | Modelos de la corrida que se muestra en el informe. |
| `models/cnn_simpsons_final.keras` e `images/` | Artefactos de iteraciones anteriores. |

## Límites y mejora siguiente

El test contiene fotogramas de la misma serie y no permite separar episodios. El barrido usa una semilla y un presupuesto acotado. Para la próxima iteración, conviene separar por episodio, repetir el barrido con más semillas y medir errores en personajes y fondos poco frecuentes. La abstención requiere revisión humana y pruebas específicas con escenas o personajes fuera de las clases conocidas. El uso propuesto es académico y de catalogación de personajes ficticios.

Las fuentes del dataset, de CRISP-DM y de explicabilidad están al final del cuaderno.
