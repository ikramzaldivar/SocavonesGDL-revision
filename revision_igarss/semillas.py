import importlib.util, sys, json
from pathlib import Path
import geopandas as gpd, numpy as np, pandas as pd, sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec); spec.loader.exec_module(tp)
print("sklearn", sklearn.__version__)
g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True).merge(pd.read_parquet("insumos_celda.parquet"), on="cell_id")
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
CALLES = ["calles_km", "vias_principales_km", "dist_via_principal_m"]
y = u.has_sinkhole.to_numpy(int); grp = u.spatial_block_id.to_numpy()
res = {}
for nombre, cols in (("RF 32", feats), ("RF 32 + calles", feats + CALLES), ("RF centro+calles+pob", ["dist_centro_m"] + CALLES + ["densidad_pob_2020_mean"])):
    X = u[cols].to_numpy("float32"); aucs = []
    for seed in range(10):
        oof = np.zeros(len(u)); m = tp.build_models()["RandomForest_Reg"]
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, grp):
            m.fit(X[tr], y[tr]); oof[va] = m.predict_proba(X[va])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    res[nombre] = aucs
    print(f"{nombre:<24s} AUC espacial media {np.mean(aucs):.3f} (min {min(aucs):.3f}, max {max(aucs):.3f})")
print("Cercanía al centro (fija)", round(roc_auc_score(y, -u.dist_centro_m), 3))
json.dump(res, open("semillas.json", "w"))
