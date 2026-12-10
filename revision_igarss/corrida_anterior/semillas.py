"""¿Cambia el AUC espacial según cómo se repartan los bloques? Repite la validación con 10 repartos distintos.

La fase 4 reparte los bloques de 4 km en 5 grupos con una sola semilla (42). Con tan pocos socavones, otro reparto
puede dar un AUC distinto; aquí se prueban las semillas 0 a 9 y se reporta el promedio, el mínimo y el máximo.
Necesita: insumos_celda.parquet (de insumos.py).
Produce: semillas.json.
"""
import importlib.util, sys, json
from pathlib import Path
import geopandas as gpd, numpy as np, pandas as pd, sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# Mismos modelos y funciones de la fase 4 (src/04_train_predict.py), cargados como módulo "tp"
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
# La versión de scikit-learn se imprime porque los resultados pueden variar un poco entre versiones
print("sklearn", sklearn.__version__)

# Celdas urbanas con las 32 variables y las columnas de insumos.py
g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True).merge(pd.read_parquet("../insumos_celda.parquet"), on="cell_id")
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
CALLES = ["calles_km", "vias_principales_km", "dist_via_principal_m"]
# y = 1 si la celda tuvo socavón; grp = bloque de 4 km al que pertenece la celda
y = u.has_sinkhole.to_numpy(int)
grp = u.spatial_block_id.to_numpy()
res = {}

# Tres versiones del Random Forest: el original, el original + calles y uno solo con variables "de ciudad"
for nombre, cols in (("RF 32", feats), ("RF 32 + calles", feats + CALLES), ("RF centro+calles+pob", ["dist_centro_m"] + CALLES + ["densidad_pob_2020_mean"])):
    X = u[cols].to_numpy("float32")
    aucs = []
    # Para cada semilla: reparte los bloques en 5 grupos y predice cada grupo con un modelo que no lo vio
    for seed in range(10):
        oof = np.zeros(len(u))
        m = tp.build_models()["RandomForest_Reg"]
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, grp):
            m.fit(X[tr], y[tr])
            oof[va] = m.predict_proba(X[va])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    res[nombre] = aucs
    print(f"{nombre:<24s} AUC espacial media {np.mean(aucs):.3f} (min {min(aucs):.3f}, max {max(aucs):.3f})")
# La cercanía al centro no se entrena, así que su AUC es el mismo con cualquier reparto
print("Cercanía al centro (fija)", round(roc_auc_score(y, -u.dist_centro_m), 3))
json.dump(res, open("semillas.json", "w"))
