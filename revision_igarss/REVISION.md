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
