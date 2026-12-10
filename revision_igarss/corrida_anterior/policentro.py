"""Línea base más exigente: distancia al centro histórico más cercano (la ZMG tiene varios centros).

Centros (coordenadas aproximadas de la plaza principal de cada cabecera dentro del área de estudio):
Guadalajara (Catedral), Zapopan (Basílica), San Pedro Tlaquepaque (Jardín Hidalgo) y Tonalá (Plaza Cihualpilli).
Se compara contra el RF completo con el mismo protocolo, y se repite la evaluación por anillos con esta distancia.

Por qué: un socavón en el centro de Zapopan está lejos de la Catedral, pero cerca de "un" centro. Si el modelo solo
supiera "qué tan céntrica es la celda", esta línea base lo alcanzaría.
Necesita: insumos_celda.parquet (de insumos.py) y fuentes.py (de ahí toma la prueba de DeLong).
Produce: resultados/policentro.json.
"""
import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats
from shapely.geometry import Point
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# Mismos modelos y funciones de la fase 4 (src/04_train_predict.py), cargados como módulo "tp"
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
# Copia y ejecuta las funciones de DeLong que están en fuentes.py, para no repetirlas aquí
fuente = open(Path(__file__).with_name("fuentes.py"), encoding="utf-8").read()
exec(fuente[fuente.index("# ---------- DeLong rápido"):fuente.index("g = gpd.read_parquet")])  # _midrank y delong

# Coordenadas (longitud, latitud) de cada centro
CENTROS = {"Guadalajara": (-103.3475, 20.6767), "Zapopan": (-103.3910, 20.7215),
           "Tlaquepaque": (-103.3128, 20.6405), "Tonalá": (-103.2340, 20.6235)}

g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True).merge(pd.read_parquet("../insumos_celda.parquet"), on="cell_id")
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
# Distancia de cada celda a los cuatro centros; se queda con la menor y anota cuál centro es
pts = gpd.GeoSeries([Point(*c) for c in CENTROS.values()], crs=4326).to_crs(u.crs)
cen = u.geometry.centroid
dist = np.vstack([cen.distance(p).to_numpy() for p in pts]).T
u["dist_policentro_m"] = dist.min(1)
u["centro_cercano"] = np.array(list(CENTROS))[dist.argmin(1)]

y = u.has_sinkhole.to_numpy(int)
y_pre = u.has_sinkhole_2020_2025.to_numpy(int)
y26 = u.has_sinkhole_2026.to_numpy(int)
grp = u.spatial_block_id.to_numpy()
# Las dos líneas base: un solo centro (Catedral) y varios centros (el más cercano)
mono = -u.dist_centro_m.to_numpy()
poli = -u.dist_policentro_m.to_numpy()
# 2,000 muestras bootstrap con bloques de 4 km elegidos al azar (con repetición)
rng = np.random.default_rng(42)
ub = np.unique(grp)
idx_b = {b: np.flatnonzero(grp == b) for b in ub}
BOOT = [np.concatenate([idx_b[b] for b in rng.choice(ub, len(ub))]) for _ in range(2000)]

print("Celdas con socavón por centro más cercano:", u[u.has_sinkhole == 1].centro_cercano.value_counts().to_dict())


def rf():
    # Random Forest nuevo con los hiperparámetros de la fase 4
    return tp.build_models()["RandomForest_Reg"]


# RF completo: predicción espacial fuera de pliegue con 10 repartos de bloques...
X = u[feats].to_numpy("float32")
oof = []
for s in range(10):
    o = np.zeros(len(u))
    m = rf()
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, grp):
        m.fit(X[tr], y[tr])
        o[va] = m.predict_proba(X[va])[:, 1]
    oof.append(o)
# ... y predicción de 2026 entrenada con 2020–2025 sin variables de 2026
pre = [c for c in feats if "2026" not in c]
m = rf()
m.fit(u[pre].to_numpy("float32"), y_pre)
p26 = m.predict_proba(u[pre].to_numpy("float32"))[:, 1]


def boot_dif(yv, a, b, fn=roc_auc_score, estr=None):
    # Intervalo del 95 % de la diferencia fn(a) − fn(b). Por defecto fn es el AUC; si se da "estr", fn es el AUC por
    # anillos y recibe también el anillo de cada celda
    v = []
    for i in BOOT:
        if yv[i].sum() == 0:
            continue
        try:
            v.append(fn(yv[i], a[i], estr[i]) - fn(yv[i], b[i], estr[i]) if estr is not None else fn(yv[i], a[i]) - fn(yv[i], b[i]))
        except (ValueError, ZeroDivisionError):
            pass
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


res = {}
print("\n== Líneas base contra el RF completo ==")
for nombre, s in (("Un centro (Catedral)", mono), ("Varios centros (el más cercano)", poli)):
    # Métricas de la línea base sola
    r = {"esp_auc": roc_auc_score(y, s), "esp_pr": average_precision_score(y, s), "esp_top20": tp.capture_at_k(y, s, 0.2),
         "auc26": roc_auc_score(y26, s), "top20_26": tp.capture_at_k(y26, s, 0.2)}
    # Ventaja del RF sobre la línea base: espacial (en cada reparto) y en 2026 (con DeLong y bootstrap)
    d_esp = [roc_auc_score(y, o) - r["esp_auc"] for o in oof]
    _, p_esp = delong(y, oof[0], s)
    d26, p26_dl = delong(y26, p26, s)
    r.update({"rf_menos_base_esp_10particiones": [float(np.mean(d_esp)), float(min(d_esp)), float(max(d_esp))], "delong_esp_p_semilla0": float(p_esp),
              "rf_menos_base_2026": float(d26), "ic_2026": boot_dif(y26, p26, s), "delong_2026_p": float(p26_dl)})
    res[nombre] = r
    print(f"{nombre:<32s} esp AUC {r['esp_auc']:.3f} PR {r['esp_pr']:.4f} top20 {100*r['esp_top20']:.1f}% | 2026 AUC {r['auc26']:.3f} top20 {100*r['top20_26']:.1f}%")
    print(f"    RF − base: espacial {np.mean(d_esp):+.3f} ({min(d_esp):+.3f} a {max(d_esp):+.3f}; DeLong p={p_esp:.2f}) | "
          f"2026 {d26:+.3f} IC [{r['ic_2026'][0]:+.3f}, {r['ic_2026'][1]:+.3f}] p={p26_dl:.3f}")
print(f"RF completo: esp AUC {np.mean([roc_auc_score(y, o) for o in oof]):.3f} | 2026 AUC {roc_auc_score(y26, p26):.3f} top20 {100*tp.capture_at_k(y26, p26, 0.2):.1f}%")

# Anillos con la distancia al centro más cercano
anillo = np.digitize(u.dist_policentro_m.to_numpy() / 1000, [3, 6, 10])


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


print("\n== Anillos por distancia al centro más cercano (0–3, 3–6, 6–10, >10 km) ==")
print("  celdas con socavón en 2026 por anillo:", [int(y26[anillo == a].sum()) for a in range(4)])
a_rf, a_po = auc_est(y26, p26, anillo), auc_est(y26, poli, anillo)
ic = boot_dif(y26, p26, poli, fn=auc_est, estr=anillo)
e_rf = np.mean([auc_est(y, o, anillo) for o in oof])
e_po = auc_est(y, poli, anillo)
res["anillos_policentro"] = {"2026_rf": a_rf, "2026_base": a_po, "dif_ic": ic, "esp_rf": float(e_rf), "esp_base": e_po}
print(f"  2026: RF {a_rf:.3f} vs varios centros {a_po:.3f} → {a_rf - a_po:+.3f} IC [{ic[0]:+.3f}, {ic[1]:+.3f}]")
print(f"  espacial: RF {e_rf:.3f} vs varios centros {e_po:.3f}")
json.dump(res, open("resultados/policentro.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
