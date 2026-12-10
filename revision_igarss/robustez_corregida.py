"""Pruebas de calles (OSM) y FABDEM repetidas con las variables de Sentinel-2 corregidas, para que el artículo use una sola corrida.

Mismo cálculo que pruebas.py (TreeSHAP de LightGBM por factor y RF de la prueba 2020–2025 → 2026), pero sobre
celdas_corregidas.parquet (de igarss_numeros.py).
Produce: resultados/robustez_corregida.json.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AQUI = Path(__file__).resolve().parent
REPO = str(AQUI.parent)
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

v = pd.read_parquet(AQUI / "celdas_corregidas.parquet")
import geopandas as gpd
g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
CALLES = ["calles_km", "vias_principales_km", "dist_via_principal_m"]
FAB = {"dem_elevation_mean": "fab_dem_elevation_mean", "slope_deg_mean": "fab_slope_deg_mean",
       "slope_deg_p90": "fab_slope_deg_p90", "tpi_local_mean": "fab_tpi_local_mean", "tpi_local_p10": "fab_tpi_local_p10"}
y, y_pre, y26 = (v[c].to_numpy(int) for c in ("has_sinkhole", "has_sinkhole_2020_2025", "has_sinkhole_2026"))


def pilar(c):
    # Factor de cada variable; las de calles van aparte
    return "Calles (control de sesgo)" if c in CALLES else tp.feature_pillar(c.replace("fab_", ""))


def shap(cols):
    # TreeSHAP de LightGBM con todos los años: % de |SHAP| medio por factor
    m = tp.build_models()["LightGBM_Reg"]
    X = v[cols].to_numpy("float32")
    m.fit(X, y)
    ct = m.named_steps["clf"].predict(m.named_steps["imp"].transform(X), pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(ct).mean(0), index=cols)
    return (100 * imp.groupby(pilar).sum() / imp.sum()).round(1).to_dict()


def temporal(cols):
    # RF entrenado con 2020–2025 sin variables de 2026, calificado con 2026
    cols = [c for c in cols if "2026" not in c]
    m = tp.build_models()["RandomForest_Reg"]
    X = v[cols].to_numpy("float32")
    m.fit(X, y_pre)
    s = m.predict_proba(X)[:, 1]
    return {"auc26": float(roc_auc_score(y26, s)), "top20": float(tp.capture_at_k(y26, s, 0.2))}


fab = [FAB.get(c, c) for c in feats]
res = {"base": {"shap": shap(feats), **temporal(feats)},
       "calles": {"shap": shap(feats + CALLES), **temporal(feats + CALLES)},
       "fabdem": {"shap": shap(fab), **temporal(fab)},
       "fabdem_calles": {"shap": shap(fab + CALLES), **temporal(fab + CALLES)}}
print(json.dumps(res, ensure_ascii=False, indent=1))
json.dump(res, open(AQUI / "resultados" / "robustez_corregida.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
