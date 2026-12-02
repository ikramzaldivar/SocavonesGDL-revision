"""Diferencia pareada (modelo − cercanía al centro) del AUC estratificado por anillo, con bootstrap por bloques."""

import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True).merge(pd.read_parquet("insumos_celda.parquet"), on="cell_id")
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
S2 = [c for c in feats if c.startswith(("ndvi", "ndbi", "delta_ndvi", "delta_ndbi", "mndwi"))]
DEM = [c for c in feats if c.startswith(("dem_", "slope_", "tpi_"))]
y = u.has_sinkhole.to_numpy(int)
y_pre = u.has_sinkhole_2020_2025.to_numpy(int)
y26 = u.has_sinkhole_2026.to_numpy(int)
grp = u.spatial_block_id.to_numpy()
km = u.dist_centro_m.to_numpy() / 1000
CORTES = [0, 3, 6, 10, 100]
anillo = np.digitize(km, CORTES[1:-1])
NOMBRES = ["0–3 km", "3–6 km", "6–10 km", "> 10 km"]
centro = -km
rng = np.random.default_rng(42)


def rf():
    return tp.build_models()["RandomForest_Reg"]


def oof_espacial(cols, seeds=range(10)):
    X = u[cols].to_numpy("float32")
    salida = []
    for s in seeds:
        o = np.zeros(len(u))
        m = rf()
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, grp):
            m.fit(X[tr], y[tr])
            o[va] = m.predict_proba(X[va])[:, 1]
        salida.append(o)
    return salida


def temporal(cols):
    pre = [c for c in cols if "2026" not in c]
    X = u[pre].to_numpy("float32")
    m = rf()
    m.fit(X, y_pre)
    return m.predict_proba(X)[:, 1]


def auc_estratificado(yv, s, estr):
    """Promedio de AUC por anillo ponderado por número de pares positivo-negativo."""
    num = den = 0.0
    for a in np.unique(estr):
        k = estr == a
        p, n = yv[k].sum(), (1 - yv[k]).sum()
        if p and n:
            num += roc_auc_score(yv[k], s[k]) * p * n
            den += p * n
    return num / den


def captura_en_anillo(yv, s, k, frac=0.2):
    return tp.capture_at_k(yv[k], s[k], frac)


ub = np.unique(grp)
idx_b = {b: np.flatnonzero(grp == b) for b in ub}
BOOT = [np.concatenate([idx_b[b] for b in rng.choice(ub, len(ub))]) for _ in range(1000)]


def ic(fn):
    v = []
    for i in BOOT:
        try:
            v.append(fn(i))
        except ValueError:
            continue
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]



import json
p_rf = temporal(feats)
p_sat = temporal(S2 + DEM)
o_rf = oof_espacial(feats, seeds=[42])[0]
out = {}
for nombre, yv, s in (("2026, RF completo", y26, p_rf), ("2026, solo satélite", y26, p_sat), ("espacial (semilla 42), RF completo", y, o_rf)):
    d0 = auc_estratificado(yv, s, anillo) - auc_estratificado(yv, centro, anillo)
    v = []
    for i in BOOT:
        try:
            v.append(auc_estratificado(yv[i], s[i], anillo[i]) - auc_estratificado(yv[i], centro[i], anillo[i]))
        except (ValueError, ZeroDivisionError):
            pass
    lo, hi = np.percentile(v, [2.5, 97.5])
    out[nombre] = [float(d0), float(lo), float(hi)]
    print(f"{nombre:<36s} modelo − centro: {d0:+.3f}  IC 95 % [{lo:+.3f}, {hi:+.3f}]")
json.dump(out, open("resultados/anillos_dif.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
