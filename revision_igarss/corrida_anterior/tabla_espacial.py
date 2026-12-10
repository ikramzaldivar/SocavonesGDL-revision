"""AUC, PR-AUC y captura en la validación por bloques, promediadas en 10 particiones, para la Tabla 3.

Qué hace: repite la validación espacial de la fase 4 (bloques de 4 km en 5 grupos) con 10 repartos distintos de los
bloques, para los tres modelos y su ensamble, y guarda el promedio, el mínimo y el máximo de cada métrica. También
calcula las mismas métricas para la línea base (cercanía a la Catedral).
Necesita: insumos_celda.parquet (de insumos.py).
Produce: resultados/tabla_espacial_10particiones.json.
"""
import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# Mismos modelos y funciones de la fase 4 (src/04_train_predict.py), cargados como módulo "tp"
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True).merge(pd.read_parquet("../insumos_celda.parquet"), on="cell_id")
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
X = u[feats].to_numpy("float32")
y = u.has_sinkhole.to_numpy(int)
grp = u.spatial_block_id.to_numpy()

# Aquí se juntan los resultados de las 10 particiones, por modelo y por métrica
filas = {k: {"auc": [], "pr": [], "top10": [], "top20": []} for k in
         ("LogReg_L2", "RandomForest_Reg", "LightGBM_Reg", "Ensemble_Rank")}


def guarda(k, s):
    # AUC, PR-AUC y captura en el 10 % y 20 % de celdas con mayor puntaje
    filas[k]["auc"].append(roc_auc_score(y, s))
    filas[k]["pr"].append(average_precision_score(y, s))
    filas[k]["top10"].append(tp.capture_at_k(y, s, 0.10))
    filas[k]["top20"].append(tp.capture_at_k(y, s, 0.20))


for seed in range(10):
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, grp))
    oof = {}
    # Cada grupo de bloques se predice con un modelo entrenado sin él ("fuera de pliegue")
    for nombre, m in tp.build_models().items():
        o = np.zeros(len(u))
        for tr, va in folds:
            m.fit(X[tr], y[tr])
            o[va] = m.predict_proba(X[va])[:, 1]
        oof[nombre] = o
        guarda(nombre, o)
    # Ensamble como en la fase 4: se convierte cada puntaje en percentil (0 a 1) y se promedian los tres
    guarda("Ensemble_Rank", np.vstack([pd.Series(v).rank(pct=True).to_numpy() for v in oof.values()]).mean(0))

# Línea base: menos distancia a la Catedral = más riesgo. No se entrena, así que da lo mismo en las 10 particiones
c = -u.dist_centro_m.to_numpy()
centro = {"auc": roc_auc_score(y, c), "pr": average_precision_score(y, c),
          "top10": tp.capture_at_k(y, c, 0.10), "top20": tp.capture_at_k(y, c, 0.20)}
# Por cada modelo y métrica se guarda [promedio, mínimo, máximo] de las 10 particiones
out = {k: {m: [float(np.mean(v)), float(np.min(v)), float(np.max(v))] for m, v in d.items()} for k, d in filas.items()}
out["Cercania_centro"] = {m: [float(v)] * 3 for m, v in centro.items()}
for k, d in out.items():
    print(f"{k:<18s} AUC {d['auc'][0]:.3f} ({d['auc'][1]:.3f}–{d['auc'][2]:.3f}) | PR {d['pr'][0]:.4f} | "
          f"top10 {100*d['top10'][0]:.1f}% | top20 {100*d['top20'][0]:.1f}% ({100*d['top20'][1]:.1f}–{100*d['top20'][2]:.1f})")
json.dump(out, open("resultados/tabla_espacial_10particiones.json", "w"), indent=1)
