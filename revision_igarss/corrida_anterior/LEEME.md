# Corrida anterior (historial)

Aquí están las pruebas que se hicieron del 1 al 2 de diciembre de 2026, antes de corregir la calibración de Sentinel-2. Se guardan como registro de cómo se llegó al artículo, pero **sus números no son los del artículo**. Los del artículo están en `../resultados/` y se explican en `../README.md`.

- `REVISION.md`: bitácora de las pruebas, con sus resultados y su lectura. La sección "Error de calibración de Sentinel-2" explica el error y por qué se rehicieron los números.
- `resultados/`: salidas de estos scripts.
- `prediccion_congelada/`: predicción del 2 de diciembre de 2026, hecha con la calibración anterior. No se modifica porque su valor está en que quedó fija antes de conocer los socavones nuevos (su huella SHA-256 está en `congelado.json` y en la versión `prediccion-congelada-2026-12-02` del repositorio).

Para volver a correr un script de aquí, hacerlo desde esta carpeta, después de `../insumos.py` (y de `../fase2_corregida.py` para `evaluar_corregido.py` y `shap_temporal.py`).
