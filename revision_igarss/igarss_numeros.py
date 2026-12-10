"""Todos los números del artículo de IGARSS 2027, con la calibración de Sentinel-2 corregida.

Qué hace, en este orden:
1) Arma la tabla de celdas con las variables de Sentinel-2 corregidas (igual que evaluar_corregido.py) y la guarda.
2) Tabla de desempeño: validación por bloques (10 particiones) y prueba 2020–2025 → 2026 para los tres modelos, el
   ensamble y la línea base de cercanía a la Catedral, con intervalos por bootstrap de bloques y prueba de DeLong.
3) Evaluación dentro de anillos de distancia al centro.
4) Aporte por fuente de datos (Sentinel-2, DEM, Imeplan y sus combinaciones) en la prueba de 2026.
5) Peso de cada factor: TreeSHAP (todos los años y sin imágenes de 2026), modelos de un solo factor y sin un factor.
Necesita: s2_corregido/ (de fase2_corregida.py), insumos_celda.parquet (de insumos.py) y fuentes.py (DeLong).
Produce: celdas_corregidas.parquet y resultados/igarss_numeros.json.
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
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# Mismos modelos y funciones de la fase 4 (src/04_train_predict.py), cargados como módulo "tp"
AQUI = Path(__file__).resolve().parent
REPO = str(AQUI.parent)
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
# Copia y ejecuta las funciones de DeLong que están en fuentes.py
fuente = open(AQUI / "fuentes.py", encoding="utf-8").read()
exec(fuente[fuente.index("# ---------- DeLong rápido"):fuente.index("g = gpd.read_parquet")])

g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True).merge(pd.read_parquet(AQUI / "insumos_celda.parquet"), on="cell_id")
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]

# ---------- 1) Variables de Sentinel-2 corregidas ----------
PARQ = AQUI / "celdas_corregidas.parquet"
if PARQ.exists():
    v = pd.read_parquet(PARQ)
else:
    meta = json.load(open(REPO + "/data/processed/rasters/rasters_metadata.json", encoding="utf-8"))
    res_m, (alto, ancho) = meta["resolution_m"], meta["shape"]
    leer = lambda n: rasterio.open(AQUI / "s2_corregido" / f"{n}.tif").read(1).astype("float32")
    R = {n: leer(n) for n in ("ndvi_2020", "ndbi_2020", "ndvi_2026", "ndbi_2026", "mndwi_2026")}
    R["dndvi_26"], R["dndbi_26"] = R["ndvi_2026"] - R["ndvi_2020"], R["ndbi_2026"] - R["ndbi_2020"]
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
            w = arr[r0[i]:r1[i], c0[i]:c1[i]]
            w = w[np.isfinite(w)]
            if w.size:
                med[i] = w.mean()
                if q:
                    pq[i] = np.percentile(w, q)
        return med, pq

    v = pd.DataFrame(u.drop(columns="geometry"))
    MAPA = {"ndvi_2020_mean": ("ndvi_2020", None), "ndvi_2026_mean": ("ndvi_2026", None), "ndbi_2020_mean": ("ndbi_2020", None),
            "ndbi_2026_mean": ("ndbi_2026", None), "delta_ndvi_2020_2026_mean": ("dndvi_26", 10),
            "delta_ndbi_2020_2026_mean": ("dndbi_26", 90), "mndwi_wet_2026_mean": ("mndwi_2026", 90)}
    for col, (capa, q) in MAPA.items():
        med, pq = resumen(R[capa], q)
        v[col] = med
        if q:
            v[col.replace("_mean", f"_p{q}")] = pq
    v.to_parquet(PARQ)

y = v.has_sinkhole.to_numpy(int)
y_pre = v.has_sinkhole_2020_2025.to_numpy(int)
y26 = v.has_sinkhole_2026.to_numpy(int)
y_new = ((y26 == 1) & (y_pre == 0)).astype(int)  # celdas de 2026 sin socavones previos
grp = v.spatial_block_id.to_numpy()
centro = -v.dist_centro_m.to_numpy()  # línea base: más cerca de la Catedral = más riesgo
anillo = np.digitize(v.dist_centro_m.to_numpy() / 1000, [3, 6, 10])
pre = [k for k in feats if "2026" not in k]  # 24 variables sin imágenes de 2026
MODELOS = ("LogReg_L2", "RandomForest_Reg", "LightGBM_Reg")

# 2,000 muestras bootstrap con bloques de 4 km; solo las que tienen algún socavón de 2026
rng = np.random.default_rng(42)
ub = np.unique(grp)
idx_b = {b: np.flatnonzero(grp == b) for b in ub}
BOOT = [i for i in (np.concatenate([idx_b[b] for b in rng.choice(ub, len(ub))]) for _ in range(2000)) if y26[i].sum() > 0]


def ic(f):
    # Intervalo del 95 % de una métrica f(índices) sobre las muestras bootstrap
    w = []
    for i in BOOT:
        try:
            w.append(f(i))
        except ValueError:
            pass
    return [float(x) for x in np.percentile(w, [2.5, 97.5])]


def auc_est(yv, s):
    # AUC dentro de cada anillo, promediado según el número de parejas (con socavón, sin socavón)
    num = den = 0.0
    for a in np.unique(anillo):
        k = anillo == a
        p, n = yv[k].sum(), (1 - yv[k]).sum()
        if p and n:
            num += roc_auc_score(yv[k], s[k]) * p * n
            den += p * n
    return num / den


def ensamble(puntajes):
    # Ensamble de la fase 4: promedio del percentil de cada modelo
    return np.vstack([pd.Series(s).rank(pct=True).to_numpy() for s in puntajes]).mean(0)


def espacial(cols, modelos=MODELOS, semillas=10):
    # Predicción fuera de pliegue con bloques de 4 km, una por partición y por modelo (más el ensamble)
    X = v[cols].to_numpy("float32")
    out = []
    for s in range(semillas):
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, grp))
        oof = {}
        for nombre in modelos:
            m = tp.build_models()[nombre]
            o = np.zeros(len(v))
            for tr, va in folds:
                m.fit(X[tr], y[tr])
                o[va] = m.predict_proba(X[va])[:, 1]
            oof[nombre] = o
        if len(modelos) > 1:
            oof["Ensemble_Rank"] = ensamble(list(oof.values()))
        out.append(oof)
    return out


def temporal(cols, modelos=MODELOS):
    # Entrena con 2020–2025 y da un riesgo a cada celda (las columnas ya deben venir sin 2026)
    X = v[cols].to_numpy("float32")
    oof = {}
    for nombre in modelos:
        m = tp.build_models()[nombre]
        m.fit(X, y_pre)
        oof[nombre] = m.predict_proba(X)[:, 1]
    if len(modelos) > 1:
        oof["Ensemble_Rank"] = ensamble(list(oof.values()))
    return oof


def comparar(a, b):
    # Diferencia de AUC 2026 entre dos puntajes: DeLong y bootstrap de bloques
    d, p = delong(y26, a, b)
    return {"dif": float(d), "ic": ic(lambda i: roc_auc_score(y26[i], a[i]) - roc_auc_score(y26[i], b[i])), "p": float(p)}


res = {"n": {"celdas": len(v), "positivas": int(y.sum()), "pos_2026": int(y26.sum()), "pos_pre": int(y_pre.sum()),
             "nuevas_2026": int(y_new.sum())}}

# ---------- 2) Tabla de desempeño ----------
print("== 2) Desempeño ==")
esp = espacial(feats)
tem = temporal(pre)
esp_tab = {}
for k in list(esp[0]) + ["Centro"]:
    sc = [o[k] for o in esp] if k != "Centro" else [centro] * len(esp)
    met = {"auc": [roc_auc_score(y, s) for s in sc], "pr": [average_precision_score(y, s) for s in sc],
           "top20": [tp.capture_at_k(y, s, 0.2) for s in sc]}
    esp_tab[k] = {m: [float(np.mean(x)), float(np.min(x)), float(np.max(x))] for m, x in met.items()}
# En la validación por bloques: ¿algún modelo se distingue de la línea base? (p de DeLong en cada partición)
for k in ("RandomForest_Reg", "Ensemble_Rank", "LogReg_L2"):
    ps = [delong(y, o[k], centro) for o in esp]
    esp_tab[k]["vs_centro"] = {"dif_media": float(np.mean([d for d, _ in ps])), "p_min": float(min(p for _, p in ps)),
                               "p_max": float(max(p for _, p in ps))}
tem_tab = {}
for k, s in list(tem.items()) + [("Centro", centro)]:
    tem_tab[k] = {"auc": float(roc_auc_score(y26, s)), "auc_ic": ic(lambda i: roc_auc_score(y26[i], s[i])),
                  "pr": float(average_precision_score(y26, s)), "top10": tp.capture_at_k(y26, s, 0.1),
                  "top20": tp.capture_at_k(y26, s, 0.2), "top20_ic": ic(lambda i: tp.capture_at_k(y26[i], s[i], 0.2)),
                  "top20_nuevas": tp.capture_at_k(y_new, s, 0.2),
                  "aciertos20": int(round(tp.capture_at_k(y26, s, 0.2) * y26.sum()))}
rf = tem["RandomForest_Reg"]
tem_tab["comparaciones"] = {"RF_vs_centro": comparar(rf, centro), "Ens_vs_centro": comparar(tem["Ensemble_Rank"], centro),
                            "RF_vs_LR": comparar(rf, tem["LogReg_L2"]), "RF_vs_LGBM": comparar(rf, tem["LightGBM_Reg"])}
tem_tab["comparaciones"]["PR_RF_vs_centro"] = {
    "dif": float(average_precision_score(y26, rf) - average_precision_score(y26, centro)),
    "ic": ic(lambda i: average_precision_score(y26[i], rf[i]) - average_precision_score(y26[i], centro[i]))}
# Socavones (eventos, no celdas) de 2026 dentro del 20 % de mayor riesgo del RF
n_top = int(round(len(rf) * 0.2))
top_mask = np.zeros(len(rf), bool)
top_mask[np.argsort(rf)[::-1][:n_top]] = True
if "sinkhole_count_2026" in v.columns:
    tem_tab["eventos_top20"] = [int(v.sinkhole_count_2026[top_mask].sum()), int(v.sinkhole_count_2026.sum())]
res["espacial"], res["temporal"] = esp_tab, tem_tab
for k, d in esp_tab.items():
    print(f"  esp {k:<18s} AUC {d['auc'][0]:.3f} ({d['auc'][1]:.3f}–{d['auc'][2]:.3f}) PR {d['pr'][0]:.4f} top20 {100*d['top20'][0]:.1f}%")
for k, d in tem_tab.items():
    if k != "comparaciones" and isinstance(d, dict):
        print(f"  2026 {k:<18s} AUC {d['auc']:.3f} {np.round(d['auc_ic'], 3)} PR {d['pr']:.4f} top20 {100*d['top20']:.1f}% "
              f"{np.round(100*np.array(d['top20_ic']))} nuevas {100*d['top20_nuevas']:.1f}%")
print("  ", json.dumps(tem_tab["comparaciones"]))

# ---------- 3) Anillos de distancia ----------
print("== 3) Anillos ==")
an = {"RF_2026": auc_est(y26, rf), "centro_2026": auc_est(y26, centro)}


def auc_est_sub(i, s):
    yv, sv, av = y26[i], s[i], anillo[i]
    num = den = 0.0
    for a in np.unique(av):
        k = av == a
        p, n = yv[k].sum(), (1 - yv[k]).sum()
        if p and n:
            num += roc_auc_score(yv[k], sv[k]) * p * n
            den += p * n
    return num / den


# Diferencia pareada por bootstrap (el AUC por anillos se recalcula en cada muestra)
an["dif_2026"] = an["RF_2026"] - an["centro_2026"]
an["dif_2026_ic"] = ic(lambda i: auc_est_sub(i, rf) - auc_est_sub(i, centro))
an["RF_esp"] = float(np.mean([auc_est(y, o["RandomForest_Reg"]) for o in esp]))
an["centro_esp"] = auc_est(y, centro)
por_anillo = {}
for a, nombre in enumerate(["0-3", "3-6", "6-10", ">10"]):
    k = anillo == a
    por_anillo[nombre] = {"n26": int(y26[k].sum()), "RF_top20": tp.capture_at_k(y26[k], rf[k], 0.2),
                          "centro_top20": tp.capture_at_k(y26[k], centro[k], 0.2), "RF_auc": float(roc_auc_score(y26[k], rf[k]))}
an["por_anillo"] = por_anillo
res["anillos"] = an
print("  ", json.dumps(an, default=float))

# ---------- 4) Aporte por fuente ----------
print("== 4) Fuentes (2026) ==")
S2 = [c for c in pre if c.startswith(("ndvi", "ndbi", "delta_ndvi", "delta_ndbi", "mndwi"))]
DEM = [c for c in pre if c.startswith(("dem_", "slope_", "tpi_"))]
IME = [c for c in pre if c not in S2 + DEM]
fu = {}
for nombre, cols in {"S2": S2, "DEM": DEM, "Imeplan": IME, "S2+DEM": S2 + DEM, "S2+Imeplan": S2 + IME,
                     "DEM+Imeplan": DEM + IME, "Todas": pre}.items():
    s = temporal(cols, ("RandomForest_Reg",))["RandomForest_Reg"]
    fu[nombre] = {"n": len(cols), "auc": float(roc_auc_score(y26, s)), "top20": tp.capture_at_k(y26, s, 0.2),
                  "vs_centro": comparar(s, centro), "anillos": auc_est(y26, s)}
    print(f"  {nombre:<12s} ({len(cols):2d}) AUC {fu[nombre]['auc']:.3f} top20 {100*fu[nombre]['top20']:.1f}% "
          f"vs centro {fu[nombre]['vs_centro']['dif']:+.3f} {np.round(fu[nombre]['vs_centro']['ic'], 3)} p={fu[nombre]['vs_centro']['p']:.3f}")
res["fuentes"] = fu

# ---------- 5) Peso de cada factor ----------
print("== 5) Factores ==")


def shap(cols, yv):
    # TreeSHAP de LightGBM como en la fase 4: % por factor y las 9 variables más influyentes
    m = tp.build_models()["LightGBM_Reg"]
    X = v[cols].to_numpy("float32")
    m.fit(X, yv)
    ct = m.named_steps["clf"].predict(m.named_steps["imp"].transform(X), pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(ct).mean(0), index=cols)
    pct = (100 * imp.groupby(tp.feature_pillar).sum() / imp.sum()).round(1).to_dict()
    return {"pct": pct, "top9": imp.sort_values(ascending=False).index[:9].tolist()}


fac = {"shap_todos": shap(feats, y), "shap_pre2026": shap(pre, y_pre)}
PIL = {}
for c in feats:
    PIL.setdefault(tp.feature_pillar(c), []).append(c)
solo, sin = {}, {}
for f, cols in PIL.items():
    cols_pre = [c for c in cols if c in pre]
    e = espacial(cols, ("RandomForest_Reg",))
    t = temporal(cols_pre, ("RandomForest_Reg",))["RandomForest_Reg"]
    solo[f] = {"n": len(cols), "n_pre": len(cols_pre), "esp": float(np.mean([roc_auc_score(y, o["RandomForest_Reg"]) for o in e])),
               "auc26": float(roc_auc_score(y26, t)), "auc26_ic": ic(lambda i: roc_auc_score(y26[i], t[i])),
               "top20": tp.capture_at_k(y26, t, 0.2), "_s": t}
    t2 = temporal([c for c in pre if c not in cols], ("RandomForest_Reg",))["RandomForest_Reg"]
    sin[f] = {"perdida26": comparar(rf, t2)}
nombres = list(solo)
pares = {}
for i, a in enumerate(nombres):
    for b in nombres[i + 1:]:
        pares[f"{a} − {b}"] = comparar(solo[a]["_s"], solo[b]["_s"])
for f in solo:
    solo[f].pop("_s")
fac.update({"solo": solo, "sin": sin, "pares": pares})
res["factores"] = fac
print("  ", json.dumps(fac, ensure_ascii=False, default=float)[:3000])

json.dump(res, open(AQUI / "resultados" / "igarss_numeros.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print("ok resultados/igarss_numeros.json")
