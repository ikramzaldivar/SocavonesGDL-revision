"""Aporte por fuente de datos: Sentinel-2, DEM e Imeplan, solas y combinadas, contra la cercanía al centro.

Mismo protocolo que las pruebas anteriores: Random Forest de la fase 4, bloques de 4 km (10 particiones),
prueba 2020–2025 → 2026 sin variables de 2026, bootstrap por bloques y DeLong.
"""
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
# ---------- DeLong rápido (Sun y Xu, 2014) ----------
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong(y_true, a, b):
    pos, neg = y_true == 1, y_true == 0
    m, n = pos.sum(), neg.sum()
    v10, v01, aucs = [], [], []
    for s in (a, b):
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(s)
        auc = (tz[pos].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((tz[pos] - tx) / n)
        v01.append(1 - (tz[neg] - ty) / m)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0] - aucs[1], 2 * stats.norm.sf(abs(z))



g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True).merge(pd.read_parquet("insumos_celda.parquet"), on="cell_id")
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
S2 = [c for c in feats if c.startswith(("ndvi", "ndbi", "delta_ndvi", "delta_ndbi", "mndwi"))]
DEM = [c for c in feats if c.startswith(("dem_", "slope_", "tpi_"))]
IME = [c for c in feats if c not in S2 + DEM]
assert len(S2) + len(DEM) + len(IME) == 32
print("Sentinel-2", len(S2), "| DEM", len(DEM), "| Imeplan", len(IME))
CENTRO = ["dist_centro_m"]

y = u.has_sinkhole.to_numpy(int)
y_pre = u.has_sinkhole_2020_2025.to_numpy(int)
y26 = u.has_sinkhole_2026.to_numpy(int)
grp = u.spatial_block_id.to_numpy()
FOLDS = {s: list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(np.zeros(len(u)), y, grp)) for s in range(10)}
rng = np.random.default_rng(42)
ub = np.unique(grp)
idx_b = {b: np.flatnonzero(grp == b) for b in ub}
BOOT = [i for i in (np.concatenate([idx_b[k] for k in rng.choice(ub, len(ub))]) for _ in range(2000)) if y26[i].sum() > 0]


def rf():
    return tp.build_models()["RandomForest_Reg"]


def espacial(cols):
    X = u[cols].to_numpy("float32")
    aucs = []
    for s in range(10):
        oof = np.zeros(len(u))
        m = rf()
        for tr, va in FOLDS[s]:
            m.fit(X[tr], y[tr])
            oof[va] = m.predict_proba(X[va])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return np.array(aucs)


def temporal(cols):
    pre = [c for c in cols if "2026" not in c]
    X = u[pre].to_numpy("float32")
    m = rf()
    m.fit(X, y_pre)
    return m.predict_proba(X)[:, 1], len(pre)


def dif(a, b):
    v = [roc_auc_score(y26[i], a[i]) - roc_auc_score(y26[i], b[i]) for i in BOOT]
    return float(np.mean(v)), [float(x) for x in np.percentile(v, [2.5, 97.5])]


centro_score = -u.dist_centro_m.to_numpy()
conjuntos = {"Sentinel-2": S2, "DEM": DEM, "Imeplan": IME}
filas = {}
combos = []
for r in (1, 2, 3):
    combos += [list(c) for c in itertools.combinations(conjuntos, r)]
for combo in combos:
    for con_centro in (False, True):
        cols = sum((conjuntos[k] for k in combo), []) + (CENTRO if con_centro else [])
        nombre = " + ".join(combo) + (" + centro" if con_centro else "")
        a = espacial(cols)
        p, n = temporal(cols)
        d_c, ic_c = dif(p, centro_score)
        _, p_dl = delong(y26, p, centro_score)
        filas[nombre] = {"n_var": len(cols), "n_var_2026": n, "esp_media": float(a.mean()), "esp_min": float(a.min()),
                         "esp_max": float(a.max()), "auc26": float(roc_auc_score(y26, p)),
                         "top20_26": tp.capture_at_k(y26, p, 0.2), "dif26_vs_centro": d_c, "ic_dif": ic_c, "delong_p": float(p_dl)}
        f = filas[nombre]
        print(f"{nombre:<38s} ({len(cols):2d}/{n:2d} var) esp {f['esp_media']:.3f} ({f['esp_min']:.3f}–{f['esp_max']:.3f}) | "
              f"2026 {f['auc26']:.3f} top20 {100*f['top20_26']:.1f}% | vs centro {d_c:+.3f} [{ic_c[0]:+.3f}, {ic_c[1]:+.3f}] p={p_dl:.3f}",
              flush=True)

ac = espacial(CENTRO)
filas["Solo centro (RF)"] = {"esp_media": float(ac.mean()), "auc26": float(roc_auc_score(y26, temporal(CENTRO)[0]))}
print("Solo centro (RF)", round(ac.mean(), 3), round(filas["Solo centro (RF)"]["auc26"], 3))
print("Cercanía al centro (puntaje directo): esp 0.801, 2026", round(roc_auc_score(y26, centro_score), 3))
json.dump(filas, open("resultados/fuentes.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
