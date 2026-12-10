# Revisión del modelo para IGARSS 2027

Esta carpeta tiene los scripts que producen todos los números y figuras del artículo para IGARSS 2027. Usan las mismas funciones de `src/04_train_predict.py`, así que primero hay que correr las fases 1 a 3 del repositorio para tener `data/processed/`.

Todo usa los índices de Sentinel-2 con la calibración corregida (ver "Error de calibración" en `corrida_anterior/REVISION.md`). Las pruebas que se hicieron antes de encontrar ese error están en `corrida_anterior/`, solo como historial; sus números no son los del artículo.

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
2. `fase2_corregida.py`: rehace los índices de Sentinel-2 con la calibración corregida, una vez por año (`--fechas` y `--nombre`). Genera `s2_corregido/`.
3. `igarss_numeros.py`: desempeño de los modelos, anillos, aporte por fuente de datos y peso de cada factor. Genera `celdas_corregidas.parquet` y `resultados/igarss_numeros.json`. Usa `delong.py` para comparar AUC.
4. `pilares_corregido.py`: permutación por factor y subconjuntos de 3 variables. Genera `resultados/pilares_corregido.json`.
5. `robustez_corregida.py`: control por densidad de calles y relieve con FABDEM. Genera `resultados/robustez_corregida.json`.
6. `igarss_fig1_col.py`, `igarss_figuras.py` e `igarss_fig_resumen.py`: figuras del artículo y del resumen.

Los pasos 4 a 6 se pueden correr en cualquier orden.

Aparte, sin relación con Sentinel-2: `literatura.py` repite la búsqueda en OpenAlex y `muestra_auditoria.py` arma el Excel para auditar 30 socavones a mano.

Cada script empieza con un texto que explica qué pregunta responde, qué necesita y qué archivo produce, y tiene comentarios en cada paso.

## De dónde sale cada número del artículo

| En el artículo | Script | Dónde está en el JSON |
|---|---|---|
| Número de celdas y de socavones (115 positivas, 53 en 2026, 49 en celdas nuevas) | `igarss_numeros.py` | `igarss_numeros.json` → `n` |
| AUC por bloques espaciales (10 particiones) de LR, RF, LGBM, ensamble y cercanía al centro | `igarss_numeros.py` | `espacial` |
| AUC de 2026, captura en el 20 % de mayor riesgo, celdas nuevas e intervalos | `igarss_numeros.py` | `temporal` |
| RF contra cercanía al centro (+0.036) | `igarss_numeros.py` | `temporal` → `comparaciones` → `RF_vs_centro` |
| Anillos: AUC 0.793 contra 0.702 y captura por anillo (Fig. 2b) | `igarss_numeros.py` | `anillos` |
| Aporte por fuente de datos (Imeplan, Sentinel-2, DEM) | `igarss_numeros.py` | `fuentes` |
| Pesos TreeSHAP por factor, con todos los años y sin 2026 (Fig. 2a) | `igarss_numeros.py` | `factores` → `shap_todos`, `shap_pre2026` |
| AUC con un solo factor y pérdida al quitar un factor | `igarss_numeros.py` | `factores` → `solo`, `sin` |
| Permutación agrupada por factor y subconjuntos de 3 variables | `pilares_corregido.py` | `pilares_corregido.json` → `perm`, `perm_calles`, `subconjuntos3` |
| Control por densidad de calles y relieve con FABDEM | `robustez_corregida.py` | `robustez_corregida.json` → `calles`, `fabdem` |
| Fig. 1 (área de estudio y mapa de riesgo de 2026) | `igarss_fig1_col.py` | `resultados/igarss_fig1_col.png` |
| Fig. 2 (pesos por factor y anillos) | `igarss_figuras.py` | `resultados/igarss_fig2.png` |
