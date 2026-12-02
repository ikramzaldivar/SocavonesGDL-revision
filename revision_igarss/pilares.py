"""Punto 4: peso de cada factor sin depender de cuántas variables tiene.

(a) modelo con un solo factor, (b) modelo sin un factor, (c) permutación agrupada por factor,
(d) subconjuntos de 3 variables por factor para igualar el número de variables.
Todo con el Random Forest de la fase 4, bloques de 4 km (10 particiones) y prueba 2020–2025 → 2026.
"""
import importlib.util
from pathlib import Path
import json
import sys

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
CALLES = ["calles_km", "vias_principales_km", "dist_via_principal_m"]
PIL = {"Uso de suelo": [c for c in feats if tp.feature_pillar(c) == "Uso de suelo y densificación"],
       "Inundación y topografía": [c for c in feats if tp.feature_pillar(c) == "Inundaciones y topografía"],
       "Drenaje": [c for c in feats if tp.feature_pillar(c) == "Presión sobre el drenaje"]}
print({k: len(v) for k, v in PIL.items()})

y = u.has_sinkhole.to_numpy(int)
y_pre = u.has_sinkhole_2020_2025.to_numpy(int)
y26 = u.has_sinkhole_2026.to_numpy(int)
grp = u.spatial_block_id.to_numpy()
SEEDS = range(10)
FOLDS = {s: list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(np.zeros(len(u)), y, grp)) for s in SEEDS}
rng = np.random.default_rng(42)
res = {}


def rf():
    return tp.build_models()["RandomForest_Reg"]


def espacial(cols, seeds=SEEDS):
    X = u[cols].to_numpy("float32")
    out = []
    for s in seeds:
        oof = np.zeros(len(u))
        m = rf()
        for tr, va in FOLDS[s]:
            m.fit(X[tr], y[tr])
            oof[va] = m.predict_proba(X[va])[:, 1]
        out.append(roc_auc_score(y, oof))
    return np.array(out)


def temporal(cols):
    pre = [c for c in cols if "2026" not in c]
    X = u[pre].to_numpy("float32")
    m = rf()
    m.fit(X, y_pre)
    return m.predict_proba(X)[:, 1], len(pre)


ub = np.unique(grp)
idx_b = {b: np.flatnonzero(grp == b) for b in ub}
BOOT = [np.concatenate([idx_b[k] for k in rng.choice(ub, len(ub))]) for _ in range(2000)]
BOOT = [i for i in BOOT if y26[i].sum() > 0]


def ic_auc(p):
    v = [roc_auc_score(y26[i], p[i]) for i in BOOT]
    return np.percentile(v, [2.5, 97.5])


def ic_dif(a, b):
    v = [roc_auc_score(y26[i], a[i]) - roc_auc_score(y26[i], b[i]) for i in BOOT]
    return np.mean(v), np.percentile(v, [2.5, 97.5])


def fila(nombre, a_esp, p26, n26):
    lo, hi = ic_auc(p26)
    r = {"esp_media": a_esp.mean(), "esp_min": a_esp.min(), "esp_max": a_esp.max(),
         "auc26": roc_auc_score(y26, p26), "auc26_ic": [lo, hi], "top20_26": tp.capture_at_k(y26, p26, 0.2), "n_var_2026": n26}
    res[nombre] = r
    print(f"{nombre:<40s} esp {r['esp_media']:.3f} ({r['esp_min']:.3f}–{r['esp_max']:.3f}) | "
          f"2026 {r['auc26']:.3f} [{lo:.3f}–{hi:.3f}] top20 {100*r['top20_26']:.1f}% ({n26} var.)")


print("\n== (a) Un solo factor ==")
p_solo = {}
for k, cols in PIL.items():
    p, n = temporal(cols)
    p_solo[k] = p
    fila(f"Solo {k} ({len(cols)})", espacial(cols), p, n)
p_all, n_all = temporal(feats)
a_all = espacial(feats)
fila("Todos (32)", a_all, p_all, n_all)

for a, b in (("Uso de suelo", "Inundación y topografía"), ("Uso de suelo", "Drenaje"), ("Inundación y topografía", "Drenaje")):
    m, ic = ic_dif(p_solo[a], p_solo[b])
    res[f"dif26 {a} - {b}"] = [m, *ic]
    print(f"  AUC 2026 {a} − {b}: {m:+.3f} [{ic[0]:+.3f} a {ic[1]:+.3f}]")

print("\n== (b) Quitando un factor ==")
for k, cols in PIL.items():
    resto = [c for c in feats if c not in cols]
    p, n = temporal(resto)
    a = espacial(resto)
    fila(f"Sin {k}", a, p, n)
    m, ic = ic_dif(p_all, p)
    res[f"perdida26 sin {k}"] = [m, *ic]
    print(f"  pérdida espacial {np.mean(a_all - a):+.3f} | pérdida 2026 {m:+.3f} [{ic[0]:+.3f} a {ic[1]:+.3f}]")

print("\n== (c) Permutación agrupada (fuera de pliegue, 10 particiones × 10 permutaciones) ==")


def perm_agrupada(grupos, base_cols):
    X = u[base_cols].to_numpy("float32")
    caidas = {k: [] for k in grupos}
    for s in SEEDS:
        oof = np.zeros(len(u))
        oof_p = {k: np.zeros((10, len(u))) for k in grupos}
        m = rf()
        for tr, va in FOLDS[s]:
            m.fit(X[tr], y[tr])
            oof[va] = m.predict_proba(X[va])[:, 1]
            for k, cols in grupos.items():
                j = [base_cols.index(c) for c in cols]
                for r in range(10):
                    Xp = X[va].copy()
                    Xp[:, j] = Xp[rng.permutation(len(va))][:, j]  # filas completas: respeta la correlación dentro del factor
                    oof_p[k][r, va] = m.predict_proba(Xp)[:, 1]
        base = roc_auc_score(y, oof)
        for k in grupos:
            caidas[k].append(np.mean([base - roc_auc_score(y, oof_p[k][r]) for r in range(10)]))
    tot = sum(np.mean(v) for v in caidas.values())
    for k, v in caidas.items():
        print(f"  {k:<28s} caída AUC {np.mean(v):.3f} ({min(v):.3f}–{max(v):.3f}) → {100*np.mean(v)/tot:.1f} % del total")
    return {k: [float(np.mean(v)), float(min(v)), float(max(v))] for k, v in caidas.items()}


res["perm"] = perm_agrupada(PIL, feats)
print(" con calles como cuarto grupo:")
res["perm_calles"] = perm_agrupada({**PIL, "Calles": CALLES}, feats + CALLES)

print("\n== (d) Subconjuntos al azar de 3 variables por factor (30 por factor, 1 partición) ==")
sub = {}
for k, cols in PIL.items():
    if len(cols) == 3:
        combos = [cols]
    else:
        combos = [list(rng.choice(cols, 3, replace=False)) for _ in range(30)]
    a = np.array([espacial(c, seeds=[0])[0] for c in combos])
    sub[k] = a.tolist()
    print(f"  {k:<28s} AUC espacial con 3 variables: mediana {np.median(a):.3f} (p10 {np.percentile(a,10):.3f}, p90 {np.percentile(a,90):.3f}, máx {a.max():.3f})")
res["subconjuntos3"] = sub

json.dump(res, open("resultados_pilares.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
