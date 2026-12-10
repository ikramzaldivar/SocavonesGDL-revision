"""Diferencia pareada (modelo − cercanía al centro) del AUC estratificado por anillo, con bootstrap por bloques.

Complemento de anillos.py: allá se calcula el AUC por anillos de cada modelo por separado; aquí se calcula la
diferencia entre el modelo y la cercanía al centro dentro de cada muestra bootstrap, para saber si la ventaja del
modelo es significativa (si el intervalo no incluye el cero).
Necesita: insumos_celda.parquet (de insumos.py).
Produce: resultados/anillos_dif.json.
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

# Misma preparación que anillos.py (datos, anillos de 0–3, 3–6, 6–10 y más de 10 km, y funciones)
g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True).merge(pd.read_parquet("../insumos_celda.parquet"), on="cell_id")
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
# Puntajes que se comparan con la cercanía al centro: RF completo y solo satélite en 2026, y RF completo en la
# validación espacial con el reparto de la fase 4 (semilla 42)
p_rf = temporal(feats)
p_sat = temporal(S2 + DEM)
o_rf = oof_espacial(feats, seeds=[42])[0]
out = {}
for nombre, yv, s in (("2026, RF completo", y26, p_rf), ("2026, solo satélite", y26, p_sat), ("espacial (semilla 42), RF completo", y, o_rf)):
    # Diferencia con todos los datos
    d0 = auc_estratificado(yv, s, anillo) - auc_estratificado(yv, centro, anillo)
    # La misma diferencia en cada muestra bootstrap; se saltan las muestras en que no se puede calcular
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
