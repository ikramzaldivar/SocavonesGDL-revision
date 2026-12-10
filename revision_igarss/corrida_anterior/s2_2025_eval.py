"""¿Mejora la prueba de 2026 si el modelo usa imágenes de 2025 en vez de solo las de 2020?

La fase 2 se corrió con --recent-dates 2025-06-01/2025-10-31 en s2_2025/ (los archivos conservan el nombre "2026"
del código, pero son de la temporada de lluvias de 2025). Aquí se resumen por celda igual que en la fase 3 y se
repite la prueba 2020–2025 → 2026 con el mismo RF, contra la versión de Carlos y contra la cercanía al centro.

Nota: esta prueba usa la calibración original de src/02. La versión con la calibración corregida está en
evaluar_corregido.py (parte 3).
Necesita: los .tif de s2_2025/, insumos_celda.parquet (de insumos.py) y fuentes.py (prueba de DeLong).
Produce: resultados/s2_2025.json.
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
pre = [c for c in feats if "2026" not in c]
meta = json.load(open(REPO + "/data/processed/rasters/rasters_metadata.json", encoding="utf-8"))
res_m, alto, ancho = meta["resolution_m"], *meta["shape"]

# Mismo resumen por celda que la fase 3 (media y, en algunas capas, un percentil extremo)
# archivo en s2_2025/: (nombre real de la variable, percentil). El NDVI 2020 se rehízo solo como control
CAPAS = {"ndvi_2026": ("ndvi_2025", None), "ndbi_2026": ("ndbi_2025", None),
         "delta_ndvi_2020_2026": ("delta_ndvi_2020_2025", 10), "delta_ndbi_2020_2026": ("delta_ndbi_2020_2025", 90),
         "mndwi_wet_2026": ("mndwi_wet_2025", 90), "ndvi_2020": ("ndvi_2020_rehecho", None)}
# Filas y columnas del ráster de 20 m que le tocan a cada celda de 250 m
c = 250.0
r0 = np.floor(u.grid_row.values * c / res_m).astype(int)
r1 = np.minimum(alto, np.ceil((u.grid_row.values + 1) * c / res_m).astype(int))
c0 = np.floor(u.grid_col.values * c / res_m).astype(int)
c1 = np.minimum(ancho, np.ceil((u.grid_col.values + 1) * c / res_m).astype(int))
nuevas = []
for archivo, (nombre, q) in CAPAS.items():
    with rasterio.open(AQUI.parent / "s2_2025" / f"{archivo}.tif") as src:
        # El ráster debe tener exactamente la misma cuadrícula que los de la fase 2
        assert src.shape == (alto, ancho)
        arr = src.read(1).astype("float32")
    med = np.full(len(u), np.nan, "float32")
    pq = np.full(len(u), np.nan, "float32")
    for i in range(len(u)):
        v = arr[r0[i]:r1[i], c0[i]:c1[i]]
        v = v[np.isfinite(v)]
        if v.size:
            med[i] = v.mean()
            if q:
                pq[i] = np.percentile(v, q)
    u[f"{nombre}_mean"] = med
    # El NDVI 2020 rehecho no entra al modelo; solo sirve para comprobar que la fase 2 se repitió igual
    if nombre != "ndvi_2020_rehecho":
        nuevas.append(f"{nombre}_mean")
    if q:
        u[f"{nombre}_p{q}"] = pq
        nuevas.append(f"{nombre}_p{q}")
print("Variables nuevas de 2025:", nuevas)
# Si r es cercano a 1, el NDVI 2020 rehecho coincide con el de Carlos
print(f"Control: NDVI 2020 rehecho contra el de Carlos, r = {u.ndvi_2020_rehecho_mean.corr(u.ndvi_2020_mean):.3f}")
print(f"NDVI medio urbano: 2020 {u.ndvi_2020_mean.mean():.3f} | 2025 {u.ndvi_2025_mean.mean():.3f} | 2026 {u.ndvi_2026_mean.mean():.3f}")

y_pre = u.has_sinkhole_2020_2025.to_numpy(int)
y26 = u.has_sinkhole_2026.to_numpy(int)
grp = u.spatial_block_id.to_numpy()
centro = -u.dist_centro_m.to_numpy()
# Anillos de distancia a la Catedral: 0–3, 3–6, 6–10 y más de 10 km
anillo = np.digitize(u.dist_centro_m.to_numpy() / 1000, [3, 6, 10])
# 2,000 muestras bootstrap con bloques de 4 km; solo las que tienen algún socavón de 2026
rng = np.random.default_rng(42)
ub = np.unique(grp)
idx_b = {b: np.flatnonzero(grp == b) for b in ub}
BOOT = [i for i in (np.concatenate([idx_b[b] for b in rng.choice(ub, len(ub))]) for _ in range(2000)) if y26[i].sum() > 0]
S2_20 = [x for x in pre if x.startswith(("ndvi", "ndbi"))]
DEM = [x for x in pre if x.startswith(("dem_", "slope_", "tpi_"))]


def temporal(cols):
    # Entrena el RF con 2020–2025 y devuelve el riesgo de cada celda
    m = tp.build_models()["RandomForest_Reg"]
    X = u[cols].to_numpy("float32")
    m.fit(X, y_pre)
    return m.predict_proba(X)[:, 1]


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


def dif(a, b, fn=None):
    # Intervalo del 95 % de la diferencia de AUC de 2026 entre dos puntajes
    v = []
    for i in BOOT:
        try:
            v.append(fn(i, a) - fn(i, b) if fn else roc_auc_score(y26[i], a[i]) - roc_auc_score(y26[i], b[i]))
        except (ValueError, ZeroDivisionError):
            pass
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


# Cada modelo con y sin las variables de 2025, para ver cuánto aportan
modelos = {
    "Carlos: pre-2026 (24 var.)": pre,
    "+ imágenes 2025 (32 var.)": pre + nuevas,
    "Solo satélite 2020": S2_20,
    "Solo satélite 2020 + 2025": S2_20 + nuevas,
    "Satélite 2020 + DEM": S2_20 + DEM,
    "Satélite 2020 + 2025 + DEM": S2_20 + nuevas + DEM,
}
p = {k: temporal(v) for k, v in modelos.items()}
out = {}
print("\n== Prueba 2026 ==")
for k, s in p.items():
    # Contra la cercanía al centro (DeLong y bootstrap) y AUC por anillos
    d, pval = delong(y26, s, centro)
    ic_c = dif(s, centro)
    est = auc_est(y26, s, anillo)
    out[k] = {"n_var": len(modelos[k]), "auc26": roc_auc_score(y26, s), "top20": tp.capture_at_k(y26, s, 0.2),
              "vs_centro": float(d), "ic_vs_centro": ic_c, "p_vs_centro": float(pval), "auc_anillos": est}
    print(f"{k:<30s} ({len(modelos[k]):2d}) AUC {out[k]['auc26']:.3f} top20 {100*out[k]['top20']:.1f}% | "
          f"vs centro {d:+.3f} [{ic_c[0]:+.3f}, {ic_c[1]:+.3f}] p={pval:.3f} | AUC por anillos {est:.3f}")

# Diferencia directa "con 2025" menos "sin 2025"
for a, b in (("+ imágenes 2025 (32 var.)", "Carlos: pre-2026 (24 var.)"), ("Solo satélite 2020 + 2025", "Solo satélite 2020"),
             ("Satélite 2020 + 2025 + DEM", "Satélite 2020 + DEM")):
    d, pval = delong(y26, p[a], p[b])
    ic_ab = dif(p[a], p[b])
    out[f"{a} − {b}"] = [float(d), ic_ab, float(pval)]
    print(f"  {a} − {b}: {d:+.3f} [{ic_ab[0]:+.3f}, {ic_ab[1]:+.3f}] p={pval:.3f}")
json.dump(out, open(AQUI / "resultados" / "s2_2025.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
