"""¿Sabe el modelo algo además de "cerca del centro"? Evaluación dentro de anillos de distancia a la Catedral.

Dentro de cada anillo todas las celdas son casi igual de céntricas, así que un AUC mayor a 0.5 ahí
viene de otra información. El AUC estratificado junta solo pares (con socavón, sin socavón) del mismo anillo.
Mismo RF, mismos bloques de 4 km (10 particiones) y misma prueba 2020–2025 → 2026 que la fase 4.

Necesita: insumos_celda.parquet (de insumos.py).
Produce: resultados/anillos.json, que usa figura_anillos.py.
"""
import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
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
# Variables que vienen solo del satélite: índices de Sentinel-2 y relieve del DEM
S2 = [c for c in feats if c.startswith(("ndvi", "ndbi", "delta_ndvi", "delta_ndbi", "mndwi"))]
DEM = [c for c in feats if c.startswith(("dem_", "slope_", "tpi_"))]
y = u.has_sinkhole.to_numpy(int)
y_pre = u.has_sinkhole_2020_2025.to_numpy(int)
y26 = u.has_sinkhole_2026.to_numpy(int)
grp = u.spatial_block_id.to_numpy()
# Anillo de cada celda según su distancia a la Catedral: 0 = 0–3 km, 1 = 3–6 km, 2 = 6–10 km, 3 = más de 10 km
km = u.dist_centro_m.to_numpy() / 1000
CORTES = [0, 3, 6, 10, 100]
anillo = np.digitize(km, CORTES[1:-1])
NOMBRES = ["0–3 km", "3–6 km", "6–10 km", "> 10 km"]
# Línea base: menos km al centro = más riesgo
centro = -km
rng = np.random.default_rng(42)


def rf():
    # Random Forest nuevo con los hiperparámetros de la fase 4
    return tp.build_models()["RandomForest_Reg"]


def oof_espacial(cols, seeds=range(10)):
    # Predicción espacial "fuera de pliegue" con cada reparto de bloques; devuelve una lista con una por semilla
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
    # Entrena con 2020–2025 sin variables de 2026 y devuelve el riesgo de cada celda
    pre = [c for c in cols if "2026" not in c]
    X = u[pre].to_numpy("float32")
    m = rf()
    m.fit(X, y_pre)
    return m.predict_proba(X)[:, 1]


def auc_estratificado(yv, s, estr):
    """Promedio de AUC por anillo ponderado por número de pares positivo-negativo."""
    # Se calcula el AUC dentro de cada anillo y se promedian; los anillos con más parejas (celda con socavón,
    # celda sin socavón) pesan más. Los anillos sin socavones o sin celdas limpias se saltan
    num = den = 0.0
    for a in np.unique(estr):
        k = estr == a
        p, n = yv[k].sum(), (1 - yv[k]).sum()
        if p and n:
            num += roc_auc_score(yv[k], s[k]) * p * n
            den += p * n
    return num / den


def captura_en_anillo(yv, s, k, frac=0.2):
    # Captura en el 20 % de mayor riesgo contando solo las celdas del anillo k
    return tp.capture_at_k(yv[k], s[k], frac)


# 1,000 muestras bootstrap con bloques de 4 km elegidos al azar (con repetición)
ub = np.unique(grp)
idx_b = {b: np.flatnonzero(grp == b) for b in ub}
BOOT = [np.concatenate([idx_b[b] for b in rng.choice(ub, len(ub))]) for _ in range(1000)]


def ic(fn):
    # Intervalo del 95 % de cualquier métrica fn; las muestras en que no se puede calcular se saltan
    v = []
    for i in BOOT:
        try:
            v.append(fn(i))
        except ValueError:
            continue
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


# Cuántas celdas y cuántas con socavón hay en cada anillo
res = {"anillos": {}}
print("Celdas y celdas con socavón por anillo (todas / 2026):")
for a, nom in enumerate(NOMBRES):
    k = anillo == a
    res["anillos"][nom] = {"celdas": int(k.sum()), "pos": int(y[k].sum()), "pos26": int(y26[k].sum())}
    print(f"  {nom:<8s} {k.sum():5d} celdas | {y[k].sum():3d} con socavón | {y26[k].sum():3d} en 2026")

# Se comparan tres puntajes: el RF completo, un RF solo con datos de satélite y la cercanía al centro
modelos = {"RF completo (32)": feats, "Solo satélite (Sentinel-2 + DEM)": S2 + DEM}
p26 = {k: temporal(v) for k, v in modelos.items()}
p26["Cercanía al centro"] = centro
oof = {k: oof_espacial(v) for k, v in modelos.items()}
oof["Cercanía al centro"] = [centro]

print("\n== AUC estratificado por anillo (solo compara celdas del mismo anillo) ==")
for k in p26:
    esp = [auc_estratificado(y, o, anillo) for o in oof[k]]
    t = auc_estratificado(y26, p26[k], anillo)
    ci = ic(lambda i, s=p26[k]: auc_estratificado(y26[i], s[i], anillo[i]))
    res[k] = {"esp_estrat": float(np.mean(esp)), "esp_rango": [float(min(esp)), float(max(esp))], "t26_estrat": t, "t26_ic": ci}
    print(f"  {k:<34s} espacial {np.mean(esp):.3f} ({min(esp):.3f}–{max(esp):.3f}) | 2026 {t:.3f} [{ci[0]:.3f}–{ci[1]:.3f}]")

# Detalle por anillo: si el modelo captura más del 20 % dentro de un anillo, le gana al azar en ese anillo
print("\n== Por anillo, prueba 2026: AUC y captura en el 20 % de mayor riesgo dentro del anillo (azar = 20 %) ==")
for a, nom in enumerate(NOMBRES):
    k = anillo == a
    if y26[k].sum() == 0:
        print(f"  {nom}: sin socavones en 2026")
        continue
    linea = []
    for mname in p26:
        auc = roc_auc_score(y26[k], p26[mname][k])
        cap = captura_en_anillo(y26, p26[mname], k)
        res["anillos"][nom][mname] = {"auc26": float(auc), "top20_26": float(cap)}
        linea.append(f"{mname.split(' (')[0]}: AUC {auc:.2f}, top20 {100*cap:.0f}%")
    print(f"  {nom} ({y26[k].sum()} celdas): " + " | ".join(linea))

json.dump(res, open("resultados/anillos.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
