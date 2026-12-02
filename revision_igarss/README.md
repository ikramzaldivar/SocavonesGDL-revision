# Revisión del modelo para IGARSS 2027

Esta carpeta tiene las pruebas que hice al modelo de la fase 4 antes de escribir el artículo para IGARSS 2027. Usan las mismas funciones de `src/04_train_predict.py`, así que primero hay que correr las fases 1 a 3 del repositorio para tener `data/processed/`.

- Los resultados y su lectura están en `REVISION.md`.
- La predicción congelada del 2 de diciembre de 2026 está en `prediccion_congelada/`.

## Insumos que hay que bajar (no se suben al repo)

Se guardan en esta misma carpeta:

- `N20W104_FABDEM.tif`: la tesela N20W104 de FABDEM V1-0, dentro de `N20W110-N30W100_FABDEM_V1-0.zip` en https://data.bris.ac.uk/datasets/25wfy0f9ukoge2gs7a5mqpq2j7/ (licencia CC BY-NC-SA 4.0).
- `osm_calles.json`: calles de OpenStreetMap descargadas con Overpass:
  ```
  [out:json][timeout:300];
  way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link|living_street)$"](20.48,-103.52,20.82,-103.20);
  out geom tags;
  ```

## Orden

Correr cada script desde esta carpeta:

1. `insumos.py`: calles por celda, distancia al centro y relieve con FABDEM. Genera `insumos_celda.parquet`.
2. `pruebas.py`: modelos simples, control por calles y FABDEM (puntos 1 a 3).
3. `semillas.py`: AUC espacial con 10 particiones distintas.
4. `pilares.py`: peso de cada factor con modelos de un solo factor, quitando un factor, permutación agrupada y subconjuntos de 3 variables (punto 4).
5. `incertidumbre.py`: intervalos por bootstrap de bloques y prueba de DeLong (punto 5).
6. `congelar.py`: predicción congelada (punto 6). No se vuelve a correr: el archivo de `prediccion_congelada/` es el que vale.
7. `temporal.py` y `figuras.py`: mapa de riesgo de la validación temporal y figuras del artículo en español e inglés.
8. `tabla_espacial.py`: AUC, PR-AUC y captura de la validación por bloques promediadas en 10 particiones (Tabla 3 del documento).
9. `fuentes.py`: aporte de Sentinel-2, DEM e Imeplan, solas y combinadas, contra la cercanía al centro.
10. `anillos.py`, `anillos_dif.py` y `figura_anillos.py`: evaluación dentro de anillos de distancia a la Catedral y su figura.
11. `policentro.py`: línea base con el más cercano de cuatro centros históricos (Guadalajara, Zapopan, Tlaquepaque y Tonalá).
12. `fase2_corregida.py`: rehace los índices de Sentinel-2 con la calibración corregida, una vez por año (`--fechas` y `--nombre`). Genera `s2_corregido/`.
13. `evaluar_corregido.py` y `s2_2025_eval.py`: efecto de la corrección y de agregar las imágenes de 2025.
14. `shap_temporal.py`: TreeSHAP sin variables de 2026, PR-AUC de 2026 y conteo de celdas (respuesta a la revisión externa).
15. `figura_shap.py`: Figura 7 del documento final.

Aparte: `literatura.py` repite la búsqueda en OpenAlex y `muestra_auditoria.py` arma el Excel para auditar 30 socavones a mano.

Cada script empieza con un texto que explica qué pregunta responde, qué necesita y qué archivo produce, y tiene comentarios en cada paso. `fuentes.py` además explica la prueba de DeLong, que otros tres scripts reutilizan.

Las salidas numéricas están en `resultados/`.
