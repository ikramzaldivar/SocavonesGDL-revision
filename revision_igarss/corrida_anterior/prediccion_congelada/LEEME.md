# Predicción congelada, 2 de diciembre de 2026

`predicciones_celdas_2026-12-02.csv` trae el riesgo de cada una de las 13,689 celdas urbanas de 250 m. El modelo se entrenó con los 129 socavones registrados hasta el 25 de noviembre de 2026. Su huella SHA-256 y el detalle del entrenamiento están en `congelado.json`.

Columnas:

- `rf_prob`: probabilidad del Random Forest de la fase 4, entrenado con las 32 variables.
- `ensamble_pct`: el ensamble de la web.
- Dos modelos simples para comparar: `base_cercania_centro` (cercanía a la Catedral) y `base_kde_2km` (densidad de socavones previos con radio de 2 km).
- Para cada puntaje, `_top10` y `_top20` marcan si la celda está en el 10 % o el 20 % de mayor riesgo.

Cómo probarla:

1. Registrar los socavones nuevos con el mismo procedimiento: prensa más plataforma, con ubicación exacta.
   - **Prueba principal:** socavones desde el 2 de diciembre de 2026.
   - **Prueba secundaria:** los del 26 de noviembre al 1 de diciembre.
2. Asignar cada uno a su celda.
3. Medir qué porcentaje cae en el top 10 % y el top 20 % de cada puntaje, y el ROC-AUC.
4. No reentrenar ni editar este archivo. Antes de evaluar, comprobar que el SHA-256 coincide con `congelado.json`.

Para que el congelado sirva como evidencia ante terceros, la fecha tiene que quedar registrada fuera de esta computadora. Por ejemplo, con un commit y una etiqueta en GitHub, o enviando la huella por correo a los profesores.
