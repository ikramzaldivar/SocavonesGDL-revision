"""Efecto de corregir la calibración de Sentinel-2 y de agregar las imágenes de 2025.

1) Compara cada variable de Sentinel-2 de la fase 3 contra la misma variable con la calibración corregida.
2) Repite el modelo de la fase 4 con las variables corregidas: AUC espacial (10 particiones), prueba de 2026,
   pesos por factor de TreeSHAP y las 9 variables más influyentes.
3) Prueba de 2026 con imágenes corregidas de 2025, contra la cercanía al centro y dentro de anillos.

Necesita: los .tif de s2_corregido/ (de fase2_corregida.py), insumos_celda.parquet (de insumos.py) y fuentes.py
(de ahí toma la prueba de DeLong).
Produce: resultados/s2_corregido.json.
"""
import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# Mismos modelos y funciones de la fase 4 (src/04_train_predict.py), cargados como módulo "tp"
AQUI = Path(__file__).resolve().parent
REPO = str(AQUI.parents[1])
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
# Copia y ejecuta las funciones de DeLong que están en fuentes.py
fuente = open(AQUI / "fuentes.py", encoding="utf-8").read()
exec(fuente[fuente.index("# ---------- DeLong rápido"):fuente.index("g = gpd.read_parquet")])

g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True).merge(pd.read_parquet(AQUI.parent / "insumos_celda.parquet"), on="cell_id")
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
meta = json.load(open(REPO + "/data/processed/rasters/rasters_metadata.json", encoding="utf-8"))
res_m, (alto, ancho) = meta["resolution_m"], meta["shape"]
# Lee los índices corregidos y calcula los cambios (Δ) contra 2020, para 2026 y para 2025
D = AQUI.parent / "s2_corregido"
leer = lambda n: rasterio.open(D / f"{n}.tif").read(1).astype("float32")
R = {n: leer(n) for n in ("ndvi_2020", "ndbi_2020", "ndvi_2025", "ndbi_2025", "mndwi_2025", "ndvi_2026", "ndbi_2026", "mndwi_2026")}
R["dndvi_26"], R["dndbi_26"] = R["ndvi_2026"] - R["ndvi_2020"], R["ndbi_2026"] - R["ndbi_2020"]
R["dndvi_25"], R["dndbi_25"] = R["ndvi_2025"] - R["ndvi_2020"], R["ndbi_2025"] - R["ndbi_2020"]

# Filas y columnas del ráster de 20 m que le tocan a cada celda de 250 m
c = 250.0
r0 = np.floor(u.grid_row.values * c / res_m).astype(int)
r1 = np.minimum(alto, np.ceil((u.grid_row.values + 1) * c / res_m).astype(int))
c0 = np.floor(u.grid_col.values * c / res_m).astype(int)
c1 = np.minimum(ancho, np.ceil((u.grid_col.values + 1) * c / res_m).astype(int))


def resumen(arr, q=None):
    # Por celda: promedio de los píxeles y, si se pide, el percentil q
    med, pq = np.full(len(u), np.nan, "float32"), np.full(len(u), np.nan, "float32")
    for i in range(len(u)):
        v = arr[r0[i]:r1[i], c0[i]:c1[i]]
        v = v[np.isfinite(v)]
        if v.size:
            med[i] = v.mean()
            if q:
                pq[i] = np.percentile(v, q)
    return med, pq


# Mismos nombres y resúmenes que la fase 3
# columna del modelo: (capa corregida, percentil que se calcula además del promedio)
MAPA = {"ndvi_2020_mean": ("ndvi_2020", None), "ndvi_2026_mean": ("ndvi_2026", None), "ndbi_2020_mean": ("ndbi_2020", None),
        "ndbi_2026_mean": ("ndbi_2026", None), "delta_ndvi_2020_2026_mean": ("dndvi_26", 10), "delta_ndbi_2020_2026_mean": ("dndbi_26", 90),
        "mndwi_wet_2026_mean": ("mndwi_2026", 90)}
corr = {}
# v = copia de la tabla con las variables de Sentinel-2 reemplazadas por las corregidas
v = u.copy()
for col, (capa, q) in MAPA.items():
    med, pq = resumen(R[capa], q)
    v[col] = med
    if q:
        col_q = col.replace("_mean", f"_p{q}")
        v[col_q] = pq
        corr[col_q] = [float(pd.Series(pq).corr(u[col_q])), float(stats.spearmanr(pq, u[col_q], nan_policy="omit")[0])]
    # Pearson compara los valores; Spearman compara el orden de las celdas
    corr[col] = [float(pd.Series(med).corr(u[col])), float(stats.spearmanr(med, u[col], nan_policy="omit")[0])]
print("== 1) Variable de Carlos contra la corregida (Pearson, Spearman) ==")
for k, (pr, sp) in corr.items():
    print(f"  {k:<28s} r = {pr:.3f} | rho = {sp:.3f} | media Carlos {u[k].mean():+.3f} → corregida {v[k].mean():+.3f}")

# Variables nuevas con las imágenes de 2025 (mismos resúmenes que las de 2026)
NUEVAS = []
for nombre, (capa, q) in {"ndvi_2025": ("ndvi_2025", None), "ndbi_2025": ("ndbi_2025", None), "delta_ndvi_2020_2025": ("dndvi_25", 10),
                          "delta_ndbi_2020_2025": ("dndbi_25", 90), "mndwi_wet_2025": ("mndwi_2025", 90)}.items():
    med, pq = resumen(R[capa], q)
    v[f"{nombre}_mean"] = med
    NUEVAS.append(f"{nombre}_mean")
    if q:
        v[f"{nombre}_p{q}"] = pq
        NUEVAS.append(f"{nombre}_p{q}")

y = u.has_sinkhole.to_numpy(int)
y_pre = u.has_sinkhole_2020_2025.to_numpy(int)
y26 = u.has_sinkhole_2026.to_numpy(int)
grp = u.spatial_block_id.to_numpy()
centro = -u.dist_centro_m.to_numpy()
# Anillos de distancia a la Catedral: 0–3, 3–6, 6–10 y más de 10 km
anillo = np.digitize(u.dist_centro_m.to_numpy() / 1000, [3, 6, 10])
# Grupos de variables sin 2026: todas (24), solo NDVI y NDBI de 2020, y relieve
pre = [k for k in feats if "2026" not in k]
S2_20 = [k for k in pre if k.startswith(("ndvi", "ndbi"))]
DEM = [k for k in pre if k.startswith(("dem_", "slope_", "tpi_"))]
# 2,000 muestras bootstrap con bloques de 4 km; solo las que tienen algún socavón de 2026
rng = np.random.default_rng(42)
ub = np.unique(grp)
idx_b = {b: np.flatnonzero(grp == b) for b in ub}
BOOT = [i for i in (np.concatenate([idx_b[b] for b in rng.choice(ub, len(ub))]) for _ in range(2000)) if y26[i].sum() > 0]


def rf():
    # Random Forest nuevo con los hiperparámetros de la fase 4
    return tp.build_models()["RandomForest_Reg"]


def espacial(df, cols):
    # AUC espacial promedio de 10 repartos de bloques (predicción fuera de pliegue)
    X = df[cols].to_numpy("float32")
    aucs = []
    for s in range(10):
        o = np.zeros(len(df))
        m = rf()
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, grp):
            m.fit(X[tr], y[tr])
            o[va] = m.predict_proba(X[va])[:, 1]
        aucs.append(roc_auc_score(y, o))
    return float(np.mean(aucs))


def temporal(df, cols):
    # Entrena con 2020–2025 y devuelve el riesgo de cada celda (las columnas ya deben venir sin 2026)
    m = rf()
    X = df[cols].to_numpy("float32")
    m.fit(X, y_pre)
    return m.predict_proba(X)[:, 1]


def shap(df, cols):
    # TreeSHAP de LightGBM como en la fase 4: % de la importancia por factor y las 9 variables más influyentes
    m = tp.build_models()["LightGBM_Reg"]
    X = df[cols].to_numpy("float32")
    m.fit(X, y)
    ct = m.named_steps["clf"].predict(m.named_steps["imp"].transform(X), pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(ct).mean(0), index=cols)
    pct = (100 * imp.groupby(tp.feature_pillar).sum() / imp.sum()).round(1).to_dict()
    return pct, imp.sort_values(ascending=False).index[:9].tolist()


def auc_est(yv, s, estr):
    # AUC por anillos: AUC dentro de cada anillo, promediado según el número de parejas (con socavón, sin socavón)
    num = den = 0.0
    for a in np.unique(estr):
        k = estr == a
        p, n = yv[k].sum(), (1 - yv[k]).sum()
        if p and n:
            num += roc_auc_score(yv[k], s[k]) * p * n
            den += p * n
    return num / den


def ic(a, b):
    # Intervalo del 95 % de la diferencia de AUC de 2026 entre dos puntajes
    w = []
    for i in BOOT:
        try:
            w.append(roc_auc_score(y26[i], a[i]) - roc_auc_score(y26[i], b[i]))
        except ValueError:
            pass
    return [float(x) for x in np.percentile(w, [2.5, 97.5])]


out = {"correlaciones": corr}
# Mismo modelo con las variables originales (u) y con las corregidas (v)
print("\n== 2) Modelo de la fase 4 con Sentinel-2 corregido ==")
for etiqueta, df in (("Carlos (sin corregir)", u), ("Corregido", v)):
    e = espacial(df, feats)
    p = temporal(df, pre)
    pct, top = shap(df, feats)
    out[etiqueta] = {"esp": e, "auc26": roc_auc_score(y26, p), "top20": tp.capture_at_k(y26, p, 0.2), "shap": pct, "top9": top}
    print(f"  {etiqueta:<22s} esp {e:.3f} | 2026 {out[etiqueta]['auc26']:.3f} top20 {100*out[etiqueta]['top20']:.1f}% | TreeSHAP {pct}")
    print(f"      top 9: {top}")

# ¿Ayuda tener imágenes más recientes (2025) para predecir 2026? Se prueba con y sin ellas en tres combinaciones
print("\n== 3) Prueba de 2026 con imágenes corregidas de 2025 ==")
mods = {"Corregido, pre-2026 (24)": pre, "Corregido + 2025": pre + NUEVAS, "Satélite 2020": S2_20, "Satélite 2020 + 2025": S2_20 + NUEVAS,
        "Satélite 2020 + DEM": S2_20 + DEM, "Satélite 2020 + 2025 + DEM": S2_20 + NUEVAS + DEM}
pp = {k: temporal(v, c_) for k, c_ in mods.items()}
for k, s in pp.items():
    d, pv = delong(y26, s, centro)
    out[k] = {"n": len(mods[k]), "auc26": roc_auc_score(y26, s), "top20": tp.capture_at_k(y26, s, 0.2), "vs_centro": [float(d), ic(s, centro), float(pv)],
              "anillos": auc_est(y26, s, anillo)}
    print(f"  {k:<28s} ({len(mods[k]):2d}) AUC {out[k]['auc26']:.3f} top20 {100*out[k]['top20']:.1f}% | vs centro {d:+.3f} {out[k]['vs_centro'][1]} p={pv:.3f} | anillos {out[k]['anillos']:.3f}")
# Diferencia directa "con 2025" menos "sin 2025" en cada combinación
for a_, b_ in (("Corregido + 2025", "Corregido, pre-2026 (24)"), ("Satélite 2020 + 2025", "Satélite 2020"), ("Satélite 2020 + 2025 + DEM", "Satélite 2020 + DEM")):
    d, pv = delong(y26, pp[a_], pp[b_])
    out[f"{a_} − {b_}"] = [float(d), ic(pp[a_], pp[b_]), float(pv)]
    print(f"  {a_} − {b_}: {d:+.3f} {ic(pp[a_], pp[b_])} p={pv:.3f}")
json.dump(out, open(AQUI / "resultados" / "s2_corregido.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
