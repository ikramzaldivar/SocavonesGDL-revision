# SocavonesGDL: revisión del modelo

Este repositorio es una **copia de revisión** de [SocavonesGDL](https://github.com/CarlosMuLa/SocavonesGDL), el modelo de susceptibilidad a socavones en la Zona Metropolitana de Guadalajara (2020–2026) del Equipo 7. No reemplaza al repositorio original: su objetivo es **poner a prueba y reforzar el modelo existente**, como lo haría un revisor, antes de escribir el artículo para IGARSS 2027.

El código del modelo (`src/`, `data/`, `web/`, `ZocavonesApp/`, `infra/`) es el del repositorio original y no se modificó. Todo lo nuevo está en la carpeta `revision_igarss/`, y usa el mismo código de entrenamiento (`src/04_train_predict.py`), los mismos modelos y los mismos bloques espaciales de 4 km.

Mapa del proyecto original: https://socavones-gdl.carlos-muniz.workers.dev

## Qué se revisó

| Prueba | Pregunta | Script |
|---|---|---|
| Reproducción | ¿Se obtienen los mismos resultados con el código actual? | `temporal.py`, `semillas.py`, `tabla_espacial.py` |
| Líneas base | ¿El modelo le gana a la sola cercanía al centro o a la densidad de calles? | `pruebas.py`, `policentro.py` |
| Incertidumbre | ¿Las diferencias entre modelos son significativas? (bootstrap por bloques y DeLong) | `incertidumbre.py` |
| Peso de cada factor | ¿El orden de los factores depende de cuántas variables tiene cada uno? | `pilares.py` |
| Sesgo de reporte | ¿El resultado cambia al controlar por la longitud de calles (OpenStreetMap)? | `pruebas.py` |
| Modelo de elevación | ¿Cambia algo con FABDEM, un DEM sin edificios? | `pruebas.py` |
| Fuentes de datos | ¿Qué aporta cada fuente (Sentinel-2, DEM, Imeplan) por sí sola? | `fuentes.py` |
| Anillos | ¿El modelo aporta algo más que la centralidad dentro de anillos de distancia al centro? | `anillos.py`, `anillos_dif.py`, `figura_anillos.py` |
| Calibración de Sentinel-2 | ¿Los índices espectrales están bien calculados? ¿Ayudan las imágenes de 2025? | `fase2_corregida.py`, `evaluar_corregido.py`, `s2_2025_eval.py` |
| Literatura | ¿Qué estudios parecidos existen? (búsqueda reproducible en OpenAlex) | `literatura.py` |
| Auditoría | Muestra de 30 socavones para revisar las etiquetas a mano | `muestra_auditoria.py` |
| Predicción congelada | Predicciones con fecha verificable para probarlas con socavones futuros | `congelar.py` |

## Resultados principales

- Se reproducen la validación temporal (AUC 0.871; 75.5 % de los socavones de 2026 en el 20 % de celdas de mayor riesgo) y los pesos de TreeSHAP del modelo original.
- El uso de suelo es el factor más fuerte en todas las pruebas. La inundación y topografía y la presión del drenaje quedan empatadas.
- La cercanía al centro es una línea base exigente: en los bloques espaciales ningún modelo la supera, pero al anticipar 2026 el Random Forest sí (p = 0.009), y también dentro de anillos de distancia.
- Ninguna fuente de datos sola le gana a la cercanía al centro; solo la combinación de las tres.
- Se encontró un error de calibración en la fase 2 (`src/02`): se restaba un desfase a las bandas infrarrojas de imágenes que ya venían corregidas, y en 2020 entraban escenas repetidas. Al corregirlo, el desempeño y el peso por factor casi no cambian, pero cambia el orden de las variables: importa el nivel de vegetación más que su pérdida reciente.
- Agregar imágenes de 2025 no mejora la predicción de 2026.

El detalle de cada prueba, con números e intervalos, está en [`revision_igarss/REVISION.md`](revision_igarss/REVISION.md), y los resultados en `revision_igarss/resultados/`.

## Predicción congelada

Las predicciones del 2 de diciembre de 2026 están en la versión [`prediccion-congelada-2026-12-02`](https://github.com/ikramzaldivar/SocavonesGDL-revision/releases/tag/prediccion-congelada-2026-12-02), con su huella SHA-256, para compararlas con los socavones que ocurran después de esa fecha.

## Cómo reproducir

1. Instalar dependencias: `pip install -r requirements.txt`
2. Generar los datos del modelo original siguiendo [PLAN.md](PLAN.md) (fases 1 a 4).
3. Desde `revision_igarss/`, correr `insumos.py` y después el script de la prueba que se quiera repetir.

Los rasters grandes (`*.tif`) y la descarga de OpenStreetMap no se incluyen; los scripts los regeneran.

## Equipo

Equipo 7, Laboratorio de Desarrollo, ITESO: Luisa Ikram Zaldívar Procel y Carlos Muñiz Lara (autor del modelo original).
