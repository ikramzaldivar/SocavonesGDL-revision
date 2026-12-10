# SocavonesGDL: revisión del modelo

Este repositorio es una **copia de revisión** de [SocavonesGDL](https://github.com/CarlosMuLa/SocavonesGDL), el modelo de susceptibilidad a socavones en la Zona Metropolitana de Guadalajara (2020–2026) del Equipo 7. No reemplaza al repositorio original: su objetivo es **poner a prueba y reforzar el modelo existente**, como lo haría un revisor, antes de escribir el artículo para IGARSS 2027.

El código del modelo (`src/`, `data/`, `web/`, `ZocavonesApp/`, `infra/`) es el del repositorio original y no se modificó. Todo lo nuevo está en la carpeta `revision_igarss/`, y usa el mismo código de entrenamiento (`src/04_train_predict.py`), los mismos modelos y los mismos bloques espaciales de 4 km.

Mapa del proyecto original: https://socavones-gdl.carlos-muniz.workers.dev

## Qué se revisó

| Prueba | Pregunta |
|---|---|
| Calibración de Sentinel-2 | ¿Los índices espectrales están bien calculados? |
| Líneas base | ¿El modelo le gana a la sola cercanía al centro? |
| Incertidumbre | ¿Las diferencias entre modelos son significativas? (bootstrap por bloques y DeLong) |
| Anillos | ¿El modelo aporta algo más que la centralidad dentro de anillos de distancia al centro? |
| Fuentes de datos | ¿Qué aporta cada fuente (Sentinel-2, DEM, Imeplan) por sí sola? |
| Peso de cada factor | ¿El orden de los factores depende de cuántas variables tiene cada uno? |
| Sesgo de reporte | ¿El resultado cambia al controlar por la densidad de calles (OpenStreetMap)? |
| Modelo de elevación | ¿Cambia algo con FABDEM, un DEM sin edificios? |
| Literatura | ¿Qué estudios parecidos existen? (búsqueda reproducible en OpenAlex) |
| Auditoría | Muestra de 30 socavones para revisar las etiquetas a mano |

Los scripts y el lugar de cada número del artículo están en [`revision_igarss/README.md`](revision_igarss/README.md).

## Resultados principales

Todos con la calibración de Sentinel-2 corregida; son los números del artículo.

- Se encontró un error de calibración en la fase 2 (`src/02`): se restaba un desfase a las bandas infrarrojas de imágenes que ya venían corregidas, y en 2020 entraban escenas repetidas. Todos los resultados se rehicieron con los índices corregidos.
- Prueba 2020–2025 → 2026: el Random Forest tiene AUC 0.868 y pone el 75.5 % de los socavones de 2026 en el 20 % de celdas de mayor riesgo, contra 0.831 y 62.3 % de la cercanía al centro (+0.036, IC 95 % 0.006 a 0.081).
- En los bloques espaciales ningún modelo supera a la cercanía al centro (RF 0.807 contra 0.801).
- Dentro de anillos de distancia al centro, el RF sigue aportando: AUC 0.793 contra 0.702.
- Ninguna fuente de datos sola le gana a la cercanía al centro; solo la combinación de las tres.
- El uso de suelo es el factor más fuerte en todas las pruebas: 64.4 % del TreeSHAP con todos los años y 46.3 % sin las imágenes de 2026. Quitarlo es lo que más baja el AUC de 2026 (0.042, contra 0.015 de inundación y topografía y 0.007 de drenaje, que no es significativo).

## Predicción congelada

Las predicciones del 2 de diciembre de 2026, hechas antes de corregir la calibración, están en [`revision_igarss/corrida_anterior/prediccion_congelada/`](revision_igarss/corrida_anterior/prediccion_congelada/) y en la versión [`prediccion-congelada-2026-12-02`](https://github.com/ikramzaldivar/SocavonesGDL-revision/releases/tag/prediccion-congelada-2026-12-02), con su huella SHA-256, para compararlas con los socavones que ocurran después de esa fecha.

## Cómo reproducir

1. Instalar dependencias: `pip install -r requirements.txt`
2. Generar los datos del modelo original siguiendo [PLAN.md](PLAN.md) (fases 1 a 4).
3. Desde `revision_igarss/`, seguir el orden de su README.

Los rasters grandes (`*.tif`) y la descarga de OpenStreetMap no se incluyen; los scripts los regeneran.

## Equipo

Equipo 7, Laboratorio de Desarrollo, ITESO: Luisa Ikram Zaldívar Procel y Carlos Muñiz Lara.
