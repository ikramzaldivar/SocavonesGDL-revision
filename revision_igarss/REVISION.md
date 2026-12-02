# Revisión tipo IGARSS, puntos 1 a 3 (1 de diciembre de 2026)

Se usaron las mismas funciones, modelos y bloques de 4 km de `src/04_train_predict.py`, con la malla actual (13,689 celdas urbanas, 115 con socavón; 2026: 53 celdas y 55 socavones). Scripts: `insumos.py`, `pruebas.py` y `semillas.py` (en el scratchpad, carpeta `revisor/`).

## Reproducción

- La validación temporal, el TreeSHAP (62.8 / 30.6 / 6.6) y el top 9 coinciden exactamente con la web.
- La validación espacial no coincide. Con `random_state=42`, la propia función da RF 0.797, LightGBM 0.762 y ensamble 0.799; la web dice 0.817, 0.784 y 0.813. La regresión logística sí coincide (0.806).
- Con 10 semillas de partición, el RF da 0.808 en promedio (rango 0.805–0.814). Conviene reportar la media y el rango.

## Punto 1: modelos simples

| Modelo | AUC espacial | AUC 2026 | Top-20 % 2026 | Top-20 % celdas nuevas |
|---|---|---|---|---|
| RF, 32 variables | 0.797 (0.808 en 10 semillas) | **0.871** | **75.5 %** | 73.5 % |
| Cercanía a la Catedral (una sola variable) | 0.801 | 0.831 | 62.3 % | 63.3 % |
| RF con centro + calles + población | 0.798 (0.811 en 10 semillas) | 0.839 | 62.3 % | 61.2 % |
| Densidad de socavones previos (KDE 2 km) | 0.783 | 0.843 | 73.6 % | 73.5 % |
| Densidad de socavones previos (KDE 1 km) | 0.758 | 0.824 | 66.0 % | 65.3 % |
| Km de calles | 0.710 | 0.745 | 43.4 % | 42.9 % |
| Densidad de población | 0.675 | 0.679 | 26.4 % | 28.6 % |

Diferencias de AUC en 2026, con bootstrap por bloques (2,000 réplicas):

- RF frente a cercanía al centro: +0.041 (IC 95 % +0.010 a +0.085).
- RF frente al RF simple: +0.031 (IC 95 % +0.004 a +0.063).
- RF frente a KDE de 1 km: +0.049 (IC 95 % −0.004 a +0.107), no significativa.

Lectura:

- En la prueba por bloques, las 32 variables no superan a la cercanía al centro.
- En 2026, el modelo sí supera a los modelos simples de centralidad, pero por poco.
- Frente a "socavones previos cerca", la diferencia no es significativa. El KDE se eligió con la banda que mejor salió en 2026, así que esa comparación favorece al modelo simple.

## Punto 2: control por sesgo de reporte (calles de OSM)

Se agregaron tres variables: km de calles, km de vías principales y distancia a vía principal.

- **Desempeño:** el AUC espacial es 0.805 (0.816 en 10 semillas) y el de 2026, 0.874. Prácticamente no cambia.
- **Peso por factor:** uso de suelo 49.1 %, calles 26.9 %, inundación y topografía 21.2 %, drenaje 2.7 %.
- **Ranking:** los km de calles pasan a ser la variable #1. Siguen NDVI 2026, ΔNDVI p10, TPI p10 y CUS.

El uso de suelo sigue siendo el primer factor, pero baja de 62.8 % a 49 %. Ojo: las calles no son solo sesgo de reporte. Los socavones se abren en la calle, donde están los colectores, así que esta variable mezcla exposición real y cobertura de prensa.

## Punto 3: FABDEM en lugar de Copernicus GLO-30

- A nivel de celda, las dos fuentes casi coinciden: r = 0.99 en pendiente media y en TPI. La pendiente media baja de 3.84° a 3.13°.
- **Desempeño:** AUC espacial 0.804 y AUC 2026 0.864. Sin cambio relevante.
- **Peso por factor:** uso de suelo 63.5 %, inundación y topografía 30.1 %, drenaje 6.4 %. Igual que antes.
- **Lo que sí cambia es el orden dentro del relieve:** el TPI p10 (los bajos del terreno) sube al lugar #2 y la pendiente media baja del #5 al #11.
- Con FABDEM y calles juntos: uso de suelo 49.5 %, calles 28.2 %, inundación y topografía 20.0 %, drenaje 2.4 %.

## Conclusión para el artículo

- **Se sostiene en las tres pruebas:** el uso de suelo es el primer factor, la inundación y topografía el segundo y el drenaje el último. La hipótesis sigue sin cumplirse.
- **Hay que matizar:** la capacidad de anticipación se explica en buena parte por la centralidad urbana y por los socavones previos. El aporte propio de las imágenes y las capas es modesto: unos +0.03 a +0.04 de AUC en 2026 frente a modelos de centralidad.
- **Hay que corregir:** la cifra de AUC espacial, y reportar el rango entre semillas.
- **En el relieve:** lo que pesa son los bajos del terreno (TPI), no la pendiente, cuando se quitan los edificios.

## Punto 4: peso de cada factor sin depender del número de variables (2 de diciembre)

Script: `revisor/pilares.py`. Usa el RF de la fase 4, 10 particiones por bloques de 4 km, la prueba 2020–2025 → 2026 y bootstrap por bloques.

| Modelo | AUC espacial (10 particiones) | AUC 2026 [IC 95 %] | Top-20 % 2026 |
|---|---|---|---|
| Solo uso de suelo (19 var.) | 0.805 (0.798–0.811) | 0.849 [0.795–0.893] | 67.9 % |
| Solo inundación y topografía (10) | 0.739 (0.727–0.748) | 0.765 [0.703–0.815] | 52.8 % |
| Solo drenaje (3) | 0.730 (0.717–0.750) | 0.787 [0.728–0.843] | 50.9 % |
| Todos (32) | 0.808 (0.805–0.814) | 0.871 [0.826–0.907] | 75.5 % |

Diferencias de AUC en 2026 entre modelos de un solo factor:

- Uso de suelo frente a inundación y topografía: +0.086 [+0.033 a +0.140].
- Uso de suelo frente a drenaje: +0.061 [+0.006 a +0.115].
- Inundación y topografía frente a drenaje: −0.025 [−0.093 a +0.044], no significativa.

Pérdida al quitar un factor:

- Sin uso de suelo: −0.038 en espacial y −0.045 en 2026 [0.016–0.074].
- Sin inundación y topografía: 0.000 en espacial y −0.012 en 2026 [0.001–0.024].
- Sin drenaje: 0.000 en espacial y −0.004 en 2026, no significativa.

Permutación agrupada (caída de AUC, parte del total):

- Uso de suelo: 0.230 (91 %).
- Drenaje: 0.012 (5 %).
- Inundación y topografía: 0.010 (4 %).
- Con las calles como cuarto grupo: uso de suelo 85 %, calles 8 %, drenaje 4 %, inundación y topografía 2 %.

Subconjuntos de 3 variables por factor (AUC espacial, mediana):

- Uso de suelo: 0.765 (máximo 0.804).
- Drenaje: 0.725, con sus 3 variables.
- Inundación y topografía: 0.661 (máximo 0.706).

**Conclusión del punto 4:**

- El uso de suelo es el primer factor en todas las pruebas, con diferencias significativas.
- El segundo lugar de inundación y topografía que da SHAP (30.6 % contra 6.6 %) **no es robusto**. Viene de que ese factor tiene 10 variables. Con el mismo número de variables, el drenaje informa igual o más, y entre los dos no hay diferencia significativa.
- Orden defendible: uso de suelo ≫ drenaje ≈ inundación y topografía.

## Punto 5: intervalos de confianza y pruebas entre modelos (2 de diciembre)

Script: `revisor/incertidumbre.py`. Bootstrap por bloques de 4 km (2,000 réplicas), intervalo de Wilson para la captura y prueba de DeLong.

**Validación temporal 2026** (53 celdas con socavón, tasa base 0.39 %):

| Modelo | AUC [IC 95 %] | PR-AUC (veces la tasa base) | Top-20 % [IC bloques] (Wilson) |
|---|---|---|---|
| RF | 0.871 [0.826–0.907] | 0.041 (10.7×) | 75.5 % [61–88] (62–85), 40/53 |
| Ensamble | 0.858 [0.809–0.901] | 0.038 (9.9×) | 73.6 % [60–88], 39/53 |
| LightGBM | 0.837 [0.780–0.885] | 0.023 (6.0×) | 71.7 % [56–84], 38/53 |
| Regresión logística | 0.831 [0.775–0.880] | 0.015 (4.0×) | 67.9 % [53–82], 36/53 |
| Cercanía al centro | 0.831 [0.763–0.882] | 0.020 (5.2×) | 62.3 % [44–80], 33/53 |

DeLong en 2026:

- RF frente a regresión logística: +0.039 (p = 0.001).
- RF frente a LightGBM: +0.034 (p = 0.014).
- RF frente a ensamble: +0.013 (p = 0.09).
- RF frente a cercanía al centro: +0.039 (p = 0.009).
- Ensamble frente a cercanía al centro: +0.027 (p = 0.11).

**Validación espacial**, con la semilla 42 y 115 celdas:

- AUC: regresión logística 0.806 [0.751–0.850], RF 0.797 [0.746–0.840], ensamble 0.799, cercanía al centro 0.801 [0.740–0.850], LightGBM 0.762.
- DeLong: RF frente a centro −0.004 (p = 0.80); RF frente a regresión logística −0.009 (p = 0.33). Solo el LightGBM queda por debajo de los demás (p ≤ 0.001).
- En PR-AUC, la cercanía al centro (0.038) supera a todos los modelos (≈0.025).

Lectura:

- En la prueba espacial, ningún modelo se distingue de la cercanía al centro.
- En 2026, el RF sí la supera (p = 0.009; IC por bloques +0.010 a +0.085), pero el ensamble no.
- El RF se eligió como "mejor" mirando 2026, entre tres algoritmos, así que esa ventaja tiene algo de selección sobre la prueba.
- Los intervalos del top 20 % son anchos (61–88 %) y se traslapan con los del centro (44–80 %).
- DeLong supone celdas independientes; el bootstrap por bloques no, y da conclusiones parecidas.

## Punto 6: predicción congelada

Está en `Entrega_final/prediccion_congelada/` y la explica su `LEEME.md`. El modelo se entrenó con los 129 socavones hasta el 25 de noviembre de 2026.

- SHA-256 del CSV: `3007977afa421e3404074cf475e5779255a3fdc6b5827e84bf41deea2efd2407`.
- Hora del congelado: 2026-12-02 06:05 UTC.
- Incluye el RF, el ensamble y los dos modelos simples, para compararlos con los socavones nuevos.
- Falta registrar la fecha fuera de esta computadora: un commit con etiqueta en GitHub o un correo con la huella.

## Revisión tipo IGARSS, segunda parte (2 de diciembre)

### Punto 3: aporte por fuente de datos

Script: `fuentes.py`. Usa el RF de la fase 4, AUC espacial promedio de 10 particiones, la prueba de 2026 sin variables de 2026 y la diferencia de AUC 2026 contra la cercanía al centro (bootstrap por bloques y DeLong). Cada modelo indica cuántas variables usa en total y cuántas en la prueba de 2026.

| Fuente (variables total / en 2026) | AUC espacial | AUC 2026 | Top-20 % 2026 | Diferencia contra centro en 2026 [IC 95 %], p |
|---|---|---|---|---|
| Sentinel-2 (10 / 2) | 0.774 | 0.799 | 54.7 % | −0.031 [−0.081, +0.028], p = 0.20 |
| DEM (5 / 5) | 0.643 | 0.738 | 45.3 % | −0.094 [−0.150, −0.039], p < 0.001 |
| Imeplan (17 / 17) | 0.795 | 0.842 | 64.2 % | +0.012 [−0.027, +0.060], p = 0.54 |
| Sentinel-2 + DEM (15 / 7) | 0.778 | 0.840 | 69.8 % | +0.010 [−0.024, +0.053], p = 0.60 |
| Sentinel-2 + Imeplan (27 / 19) | 0.808 | 0.859 | 73.6 % | +0.029 [−0.004, +0.074], p = 0.10 |
| DEM + Imeplan (22 / 22) | 0.797 | 0.863 | 64.2 % | +0.032 [−0.006, +0.083], p = 0.07 |
| **Las tres (32 / 24)** | 0.808 | **0.871** | 75.5 % | **+0.041 [+0.010, +0.085], p = 0.009** |
| Las tres + centro (33 / 25) | 0.813 | 0.872 | 75.5 % | +0.042 [+0.014, +0.083], p = 0.004 |
| Línea base: cercanía al centro | 0.801 | 0.831 | 62.3 % | — |

Lectura:

- **Ninguna fuente sola supera a la cercanía al centro.** La observación de la Tierra sola (Sentinel-2 + DEM) da 0.778 en la prueba espacial y 0.840 en 2026, sin diferencia significativa.
- **Solo la fusión de las tres fuentes supera a la centralidad en 2026.**
- **Sentinel-2 y el DEM agregan algo a las capas del Imeplan:** el AUC 2026 sube de 0.842 a 0.859–0.871.
- **Limitación importante:** en la prueba temporal, Sentinel-2 aporta solo 2 variables (NDVI y NDBI de 2020).

### Punto 2: literatura (OpenAlex, 11 consultas; `literatura.py`)

- **Trabajos muy parecidos que ya existen:**
  - Shenzhen, 2026 (Applied Sciences, doi:10.3390/app16157541): 1,687 colapsos urbanos, LightGBM, validación espacial y temporal y SHAP agrupado, con AUC de 0.905 y 0.884.
  - Hangzhou, 2025 (Geomatics, Natural Hazards and Risk, doi:10.1080/19475705.2025.2491473): XGBoost con SHAP en mapas.
  - Palermo, 2025, y Roma, 2022: socavones antrópicos con aprendizaje automático.
  - Zhejiang, 2024 (ISPRS IJGI, doi:10.3390/ijgi13040133): inventario de colapsos construido a partir de noticias.
- **No encontramos** estudios de socavones con percepción remota en Guadalajara ni en el resto de México. Lo que hay en México es InSAR de subsidencia (Ciudad de México y el centro del país; Ciudad Guzmán, Jalisco). Tampoco salieron artículos de IGARSS sobre socavones entre los primeros 50 resultados de conferencias.
- **Lo que sí es nuestro:**
  1. La región: el primer caso en México y América Latina que encontramos.
  2. El inventario de prensa y reportes ciudadanos en un lugar sin datos oficiales.
  3. La comparación contra la centralidad urbana y el análisis del sesgo por número de variables, que los trabajos anteriores no reportan.
  4. La predicción congelada para una prueba hacia adelante.

### Punto 1: criterios

IGARSS 2027 no publica un formulario de revisión. La convocatoria pide trabajos "originales, innovadores y reproducibles", y los artículos completos pasan revisión por pares. Usamos los criterios estándar de IEEE.

| Criterio | Calificación (1–5) | Evidencia |
|---|---|---|
| Relevancia para CCT.29 | 5 | La sesión pide dinámica urbana y de infraestructura, riesgos y "limited ground observations" en América Latina |
| Originalidad | 3 | El método ya existe (Shenzhen, Hangzhou, Konya); lo nuevo es la región, el inventario, la línea base de centralidad y la predicción congelada |
| Calidad técnica | 3 | Validación espacial y temporal, IC, DeLong, robustez por factor y FABDEM; pero n = 129, solo 53 celdas de prueba y sesgo de prensa |
| Aporte de percepción remota | 2–3 | La observación de la Tierra sola no supera a la centralidad; solo agrega en fusión con el Imeplan |
| Claridad y reproducibilidad | 4 | Código, datos y predicción congelada abiertos; falta condensarlo a 4 páginas |

### Punto 4: auditoría de etiquetas

`resultados/auditoria_30_socavones.xlsx` contiene 30 socavones al azar (semilla 42), con su nota candidata y columnas para revisar si es un socavón, si la ubicación está a menos de 250 m, si hay duplicado y si la causa coincide.

- 18 registros tienen su nota candidata, 9 hay que buscarlos a mano y 3 son reportes ciudadanos.
- En la mejor nota encontrada, la fecha difiere de 0 a 12 días (mediana de 1 día) respecto a la fecha de la base. Hay que revisar si la base usa la fecha del evento o la de publicación.

### Evaluación dentro de anillos de distancia a la Catedral (2 de diciembre)

Script: `anillos.py` y `anillos_dif.py`. Anillos de 0–3, 3–6, 6–10 y más de 10 km. El AUC estratificado solo compara celdas del mismo anillo.

| Modelo | AUC estratificado espacial | AUC estratificado 2026 [IC 95 %] |
|---|---|---|
| RF completo | 0.712 (0.707–0.722) | 0.801 [0.721–0.863] |
| Solo satélite (Sentinel-2 + DEM) | 0.676 | 0.754 [0.676–0.815] |
| Cercanía al centro | 0.671 | 0.702 [0.581–0.803] |

Diferencia pareada, modelo menos centro:

- RF completo en 2026: **+0.099 [+0.022, +0.188]**.
- Solo satélite en 2026: +0.052 [−0.023, +0.135], no significativa.
- Prueba espacial: +0.028 [−0.062, +0.122], no significativa.

Por anillo, en 2026 (captura en el 20 % con más riesgo dentro del anillo; el azar da 20 %):

| Anillo | Celdas con socavón en 2026 | RF completo | Cercanía al centro |
|---|---|---|---|
| 0–3 km | 13 | 31 % (AUC 0.61) | 23 % |
| 3–6 km | 16 | 44 % (AUC 0.73) | 25 % |
| 6–10 km | 15 | 40 % (AUC 0.69) | 27 % |
| > 10 km | 9 | 100 % (AUC 0.89) | 67 % |

Lectura:

- **El modelo sí sabe algo además de "cerca del centro" al anticipar 2026.** Entre celdas igual de céntricas, distingue mejor que la distancia (+0.10, significativo).
- **En la prueba espacial esa ventaja no se distingue del ruido.**
- **Dentro del centro histórico (0–3 km) el modelo distingue poco** (AUC 0.61). Ahí faltan variables de la red: edad, material y estado.
- **Cada anillo tiene solo 9 a 16 celdas de 2026**, así que las cifras por anillo son ruidosas.

### Línea base de varios centros (2 de diciembre)

Script: `policentro.py`. Usa la distancia al centro histórico más cercano: Guadalajara (Catedral), Zapopan (Basílica), Tlaquepaque (Jardín Hidalgo) y Tonalá (Plaza Cihualpilli).

- **Es una línea base más débil que la del centro único:** AUC espacial 0.729 contra 0.801, y AUC 2026 0.785 (top 20 % 58.5 %) contra 0.831.
- **Los socavones se concentran alrededor del centro de Guadalajara, no del de cada municipio:** 61 de las 115 celdas con socavón tienen a Guadalajara como centro más cercano.
- **Frente a esta línea base, el RF le gana en las dos pruebas:**
  - Espacial: +0.079, p < 0.001.
  - 2026: +0.086, IC [+0.028, +0.157].
  - Dentro de anillos medidos con esta distancia, en 2026: 0.798 contra 0.539.
- **Conclusión:** la distancia a la Catedral es la línea base más exigente, y es la que conviene reportar. Al revisor le podemos decir que probamos la alternativa de varios centros y que resultó más débil.

### Error de calibración de Sentinel-2 en la fase 2, y prueba con imágenes de 2025 (2 de diciembre)

**El error.** En el catálogo Earth Search, los valores crudos de todas las escenas (2020, 2025 y 2026) ya vienen sin el +1000 de la línea base 04.00: el rojo tiene un percentil 5 de 230 a 400. Aun así, el STAC declara un offset de −0.1.

- La regla de `src/02` aplica −0.1 cuando el percentil 5 de una banda es ≥ 950, y lo decide **banda por banda**.
- En NIR y SWIR16, que son brillantes, casi siempre se aplica; en rojo y verde, no.
- Resultado: se le resta 0.1 al NIR y al SWIR en todas las escenas de 2026, en todas las de 2025 y en 4 de las 8 de 2020. Eso sesga NDVI, NDBI y MNDWI.
- Además, en 2020 entraban escenas duplicadas (la misma fecha con versión `_0` y `_1`).

**La corrección** (`fase2_corregida.py`) usa offset 0 en todas las bandas y una escena por fecha. Con ella, el NDVI medio queda en 0.42 (2020), 0.43 (2025) y 0.49 (2026), contra 0.34 y 0.32 en la versión original.

**Qué tanto cambian las variables** (correlación por celda entre la versión de Carlos y la corregida):

- NDVI y NDBI: r de 0.98 a 0.99. El orden entre celdas casi no cambia.
- ΔNDVI y ΔNDBI: r de 0.88 a 0.96.
- MNDWI: r de 0.71 a 0.82. Es la variable más afectada.

**Qué cambia en el modelo de la fase 4:**

| | AUC espacial | AUC 2026 | TreeSHAP (uso / agua y terreno / drenaje) |
|---|---|---|---|
| Original | 0.808 | 0.871 | 62.8 / 30.6 / 6.6 |
| Corregido | 0.807 | 0.868 | 64.4 / 27.8 / 7.8 |

El top 9 corregido queda así: NDVI 2026, NDVI 2020, **presión del drenaje (sube del #6 al #3)**, densidad de población, TPI p10, CUS, **ΔNDVI p10 (baja del #2 al #7)**, pendiente y ΔNDBI. El MNDWI sale del top 9.

**Las imágenes de 2025, ya corregidas, no mejoran la prueba de 2026:**

- Modelo completo con 2025 frente a sin 2025: −0.008, IC [−0.024, +0.007].
- Solo satélite con 2025 frente a sin 2025: +0.029, IC [−0.031, +0.081], no significativo.
- Ninguna versión de solo satélite supera a la cercanía al centro.

**Conclusión:**

- El hallazgo principal no cambia: el uso de suelo es el primer factor, y el desempeño es el mismo.
- Lo que sí cambia es la lectura de las variables. Lo que pesa es el **nivel de vegetación** (NDVI), no tanto su **pérdida** (ΔNDVI), que en parte era un artefacto del error. La presión del drenaje sube.
- Que el satélite aporte poco **no** se debía a usar solo imágenes de 2020: las imágenes recientes no agregan información.

### Respuesta a una revisión externa (2 de diciembre; `shap_temporal.py`)

- **TreeSHAP sin fuga temporal.** LightGBM entrenado solo con socavones de 2020–2025 y sin las 8 variables de 2026:
  uso de suelo 52.9 %, inundación y topografía 30.8 %, drenaje 16.3 % (con las variables de Carlos); con Sentinel-2
  corregido, 46.3 / 41.9 / 11.8. Top 3 en ambos: NDBI 2020, presión del drenaje y TPI p10. El uso de suelo sigue primero,
  pero el 62.8 % depende en parte de las imágenes de 2026.
- **PR-AUC 2026** (prevalencia 0.39 %): RF 0.041 [0.012, 0.091] contra centro 0.020 [0.011, 0.032]; diferencia con IC
  [−0.015, 0.069], no significativa. En los bloques espaciales la línea base tiene mejor PR-AUC (0.038 contra 0.027).
- **Conteo de celdas:** 115 con socavón = 66 (2020–2025) + 53 (2026) − 4 en ambos periodos; 49 celdas nuevas en 2026.
  Prevalencia total 0.84 %.
