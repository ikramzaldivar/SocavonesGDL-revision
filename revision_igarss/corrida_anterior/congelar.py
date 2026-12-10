"""Punto 6: congela hoy las predicciones para probarlas con socavones posteriores.

Entrena con todos los socavones hasta el 25-nov-2026 y guarda, por celda, el puntaje del RF, del ensamble y de
dos modelos simples (cercanía al centro y densidad de socavones previos), con su huella SHA-256.

Para qué sirve: es una prueba que no se puede "acomodar" después. Las predicciones quedan fijas hoy; cuando
aparezcan socavones nuevos se revisa si cayeron en las celdas marcadas como de mayor riesgo. La huella SHA-256 es
como una firma del archivo: si alguien cambia aunque sea un número, la huella ya no coincide.
Necesita: insumos_celda.parquet (de insumos.py).
Produce: prediccion_congelada/predicciones_celdas_2026-12-02.csv y prediccion_congelada/congelado.json.
No se vuelve a correr: el archivo que ya está en prediccion_congelada/ es el que vale.
"""
import hashlib
from pathlib import Path
import importlib.util
import json
import sys
from datetime import datetime, timezone

import geopandas as gpd
import numpy as np
import pandas as pd
import sklearn

# Mismos modelos y funciones de la fase 4 (src/04_train_predict.py), cargados como módulo "tp"
REPO = str(Path(__file__).resolve().parents[2])
OUT = str(Path(__file__).resolve().parent / "prediccion_congelada")
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True).merge(pd.read_parquet("../insumos_celda.parquet"), on="cell_id")
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
# Lista de socavones limpia de la fase 1 (solo para anotar cuántos hay y la última fecha)
s = gpd.read_parquet(REPO + "/data/processed/sinkholes_clean.parquet")
y = u.has_sinkhole.to_numpy(int)
X = u[feats].to_numpy("float32")

# Entrena los tres modelos de la fase 4 con todas las celdas y todos los socavones
probs = {}
for nombre, m in tp.build_models().items():
    m.fit(X, y)
    probs[nombre] = m.predict_proba(X)[:, 1]
# Ensamble: puntaje de cada modelo convertido en percentil (0 a 1) y promediado
ens = np.vstack([pd.Series(v).rank(pct=True).to_numpy() for v in probs.values()]).mean(0)

# Modelo simple de comparación: densidad de socavones previos con una campana de 2 km
# (más riesgo donde ya hubo socavones cerca)
cx, cy = u.geometry.centroid.x.to_numpy(), u.geometry.centroid.y.to_numpy()
px, py = cx[y == 1], cy[y == 1]
kde = np.zeros(len(u))
for i in range(0, len(u), 2000):
    d2 = (cx[i:i + 2000, None] - px[None]) ** 2 + (cy[i:i + 2000, None] - py[None]) ** 2
    kde[i:i + 2000] = np.exp(-d2 / (2 * 2000.0 ** 2)).sum(1)

# Tabla final: una fila por celda con su ubicación, los cuatro puntajes y si ya tuvo socavón
t = pd.DataFrame({
    "cell_id": u.cell_id, "x_utm13n": cx.round(1), "y_utm13n": cy.round(1),
    "rf_prob": probs["RandomForest_Reg"].round(6), "ensamble_pct": ens.round(6),
    "base_cercania_centro": (-u.dist_centro_m).round(1), "base_kde_2km": kde.round(6),
    "socavon_hasta_2026_11_25": y,
})
# Para cada puntaje se marca (1/0) si la celda está en el 10 % y en el 20 % de mayor riesgo
for col in ("rf_prob", "ensamble_pct", "base_cercania_centro", "base_kde_2km"):
    rk = t[col].rank(pct=True, method="first")
    t[f"{col}_top10"] = (rk > 0.9).astype(int)
    t[f"{col}_top20"] = (rk > 0.8).astype(int)
ruta = OUT + "/predicciones_celdas_2026-12-02.csv"
t.to_csv(ruta, index=False, float_format="%.6f")
# Huella SHA-256 del CSV ya guardado
huella = hashlib.sha256(open(ruta, "rb").read()).hexdigest()

# Ficha de la predicción: cuándo se congeló, con qué datos y cómo se va a evaluar
meta = {
    "congelado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "sha256_csv": huella,
    "entrenamiento": {"socavones": int(len(s)), "celdas_positivas": int(y.sum()), "ultima_fecha": str(s.fecha.max().date()),
                      "variables": feats, "commit_repo": "10c7928", "sklearn": sklearn.__version__},
    "prueba": {
        "principal": "socavones con fecha desde el 2026-12-02, ubicados con el mismo procedimiento (prensa + plataforma)",
        "secundaria": "socavones del 2026-11-26 al 2026-12-01 (posteriores a los datos, pero anteriores al congelado)",
        "metricas": "captura en el 10 % y 20 % de celdas de mayor riesgo, ROC-AUC, y lo mismo para los dos modelos simples",
        "regla": "no se reentrena ni se cambia nada de este archivo; si cambia el SHA-256, la prueba no vale",
    },
}
json.dump(meta, open(OUT + "/congelado.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("celdas", len(t), "| sha256", huella)
print("top20 RF incluye", int(t.rf_prob_top20.sum()), "celdas")
