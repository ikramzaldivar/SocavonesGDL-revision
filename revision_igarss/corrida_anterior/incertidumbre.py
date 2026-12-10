"""Punto 5: intervalos de confianza y pruebas entre modelos.

- Bootstrap por bloques de 4 km (2,000 réplicas) para AUC, PR-AUC y captura en el 10 % y 20 %.
- Intervalo de Wilson para la captura (cuenta de celdas).
- Prueba de DeLong entre pares de modelos (supone celdas independientes; el bootstrap por bloques no).

Para qué sirve: con tan pocos socavones, un AUC de 0.87 podría ser 0.80 o 0.92 con otra muestra. Los intervalos
dicen qué tan seguro es cada número, y DeLong dice si la diferencia entre dos modelos es real o puede ser casualidad.
Necesita: insumos_celda.parquet (de insumos.py).
Produce: resultados_incertidumbre.json.
"""
import importlib.util
from pathlib import Path
import json
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats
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
# Variables sin las de 2026, para la prueba temporal
pre = [c for c in feats if "2026" not in c]
y = u.has_sinkhole.to_numpy(int)
y_pre = u.has_sinkhole_2020_2025.to_numpy(int)
y26 = u.has_sinkhole_2026.to_numpy(int)
grp = u.spatial_block_id.to_numpy()
rng = np.random.default_rng(42)
res = {}


# ---------- DeLong rápido (Sun y Xu, 2014) ----------
# Compara el AUC de dos modelos calificados con las mismas celdas; devuelve la diferencia y su valor p
# (la explicación paso a paso está en fuentes.py, que tiene las mismas dos funciones)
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


def wilson(k, n, z=1.96):
    # Intervalo del 95 % para una proporción k/n (por ejemplo, 37 de 49 celdas capturadas).
    # Funciona mejor que el intervalo normal cuando n es chico o la proporción está cerca de 0 o 1
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


# Muestras bootstrap: 2,000 ciudades armadas con bloques de 4 km elegidos al azar (con repetición).
# Se remuestrean bloques y no celdas porque las celdas vecinas se parecen entre sí
ub = np.unique(grp)
idx_b = {b: np.flatnonzero(grp == b) for b in ub}
BOOT = [np.concatenate([idx_b[k] for k in rng.choice(ub, len(ub))]) for _ in range(2000)]


def ic(yv, s):
    # Intervalo del 95 % de cada métrica: el 2.5 % y el 97.5 % de los valores en las 2,000 muestras
    out = {"auc": [], "pr": [], "top10": [], "top20": []}
    for i in BOOT:
        # Una muestra sin celdas con socavón no se puede calificar
        if yv[i].sum() == 0:
            continue
        out["auc"].append(roc_auc_score(yv[i], s[i]))
        out["pr"].append(average_precision_score(yv[i], s[i]))
        out["top10"].append(tp.capture_at_k(yv[i], s[i], 0.10))
        out["top20"].append(tp.capture_at_k(yv[i], s[i], 0.20))
    return {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in out.items()}


def resumen(nombre, yv, s, clave):
    # Calcula las métricas, sus intervalos y el de Wilson para la captura en el 20 %, y lo imprime en una línea
    # tasa base = proporción de celdas con socavón; es lo que daría la PR-AUC de un modelo al azar
    base = yv.mean()
    pt = {"auc": roc_auc_score(yv, s), "pr": average_precision_score(yv, s),
          "top10": tp.capture_at_k(yv, s, 0.10), "top20": tp.capture_at_k(yv, s, 0.20)}
    ci = ic(yv, s)
    k20 = int(round(pt["top20"] * yv.sum()))
    w = wilson(k20, int(yv.sum()))
    res.setdefault(clave, {})[nombre] = {"punto": pt, "ic_bloques": ci, "wilson_top20": w, "tasa_base": base}
    print(f"{nombre:<24s} AUC {pt['auc']:.3f} [{ci['auc'][0]:.3f}–{ci['auc'][1]:.3f}] | "
          f"PR-AUC {pt['pr']:.4f} [{ci['pr'][0]:.4f}–{ci['pr'][1]:.4f}] = {pt['pr']/base:.1f}× la tasa base | "
          f"top10 {100*pt['top10']:.1f}% [{100*ci['top10'][0]:.0f}–{100*ci['top10'][1]:.0f}] | "
          f"top20 {100*pt['top20']:.1f}% [{100*ci['top20'][0]:.0f}–{100*ci['top20'][1]:.0f}] "
          f"(Wilson {100*w[0]:.0f}–{100*w[1]:.0f}; {k20}/{int(yv.sum())})")


# ---------- Validación temporal 2026 ----------
# Los tres modelos se entrenan con 2020–2025 y se califican con 2026
print("== Validación temporal 2026 (tasa base", round(y26.mean(), 4), ") ==")
X = u[pre].to_numpy("float32")
p26 = {}
for nombre, m in tp.build_models().items():
    m.fit(X, y_pre)
    p26[nombre] = m.predict_proba(X)[:, 1]
# Ensamble (promedio de percentiles de los tres) y línea base (cercanía a la Catedral)
p26["Ensemble_Rank"] = np.vstack([pd.Series(v).rank(pct=True).to_numpy() for v in p26.values()]).mean(0)
p26["Cercanía al centro"] = -u.dist_centro_m.to_numpy()
for k, v in p26.items():
    resumen(k, y26, v, "temporal")

# Pares de modelos que se comparan con DeLong
print("\nDeLong en 2026 (diferencia de AUC, p):")
pares = [("RandomForest_Reg", "LogReg_L2"), ("RandomForest_Reg", "LightGBM_Reg"), ("RandomForest_Reg", "Ensemble_Rank"),
         ("LogReg_L2", "LightGBM_Reg"), ("RandomForest_Reg", "Cercanía al centro"), ("Ensemble_Rank", "Cercanía al centro")]
res["delong_temporal"] = {}
for a, b in pares:
    d, p = delong(y26, p26[a], p26[b])
    res["delong_temporal"][f"{a} vs {b}"] = [d, p]
    print(f"  {a} − {b}: {d:+.3f}, p = {p:.3f}")

# ---------- Validación espacial (partición de la fase 4, semilla 42) ----------
# Mismo reparto de bloques que la fase 4; cada grupo se predice con un modelo que no lo vio
print("\n== Validación espacial, bloques de 4 km (semilla 42; tasa base", round(y.mean(), 4), ") ==")
Xa = u[feats].to_numpy("float32")
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(Xa, y, grp))
oof = {}
for nombre, m in tp.build_models().items():
    o = np.zeros(len(u))
    for tr, va in folds:
        m.fit(Xa[tr], y[tr])
        o[va] = m.predict_proba(Xa[va])[:, 1]
    oof[nombre] = o
oof["Ensemble_Rank"] = np.vstack([pd.Series(v).rank(pct=True).to_numpy() for v in oof.values()]).mean(0)
oof["Cercanía al centro"] = -u.dist_centro_m.to_numpy()
for k, v in oof.items():
    resumen(k, y, v, "espacial")
print("\nDeLong espacial:")
res["delong_espacial"] = {}
for a, b in pares:
    d, p = delong(y, oof[a], oof[b])
    res["delong_espacial"][f"{a} vs {b}"] = [d, p]
    print(f"  {a} − {b}: {d:+.3f}, p = {p:.3f}")

json.dump(res, open("resultados_incertidumbre.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
