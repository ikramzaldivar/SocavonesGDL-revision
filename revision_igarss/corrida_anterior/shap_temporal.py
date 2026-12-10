"""Respuesta a la revisión externa (2 de diciembre).

1) TreeSHAP sin fuga temporal: LightGBM entrenado solo con socavones de 2020–2025 y sin las variables de 2026
   (las 24 de la prueba temporal), con las variables de Carlos y con Sentinel-2 corregido.
2) PR-AUC en 2026 del RF contra la cercanía al centro, con IC por bootstrap de bloques.
3) Conteo de celdas por periodo (para aclarar denominadores).

Por qué el punto 1: el SHAP de la fase 4 usa imágenes de 2026, del mismo temporal que los socavones de 2026; eso
puede inflar el peso del uso de suelo ("fuga" de información). Aquí se repite sin esas imágenes.
Por qué el punto 2: con tan pocas celdas con socavón (0.39 % en 2026), el AUC puede verse bien aunque la lista de
celdas de mayor riesgo tenga muchas falsas alarmas; la PR-AUC lo detecta. Su valor al azar es la prevalencia.
Necesita: insumos_celda.parquet (de insumos.py) y s2_corregido/ (de fase2_corregida.py).
Produce: resultados/shap_temporal.json.
"""
import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from sklearn.metrics import average_precision_score, roc_auc_score

# Mismos modelos y funciones de la fase 4 (src/04_train_predict.py), cargados como módulo "tp"
AQUI = Path(__file__).resolve().parent
REPO = str(AQUI.parents[1])
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True).merge(pd.read_parquet(AQUI.parent / "insumos_celda.parquet"), on="cell_id")
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
# Las 24 variables que no dependen de imágenes de 2026
pre = [c for c in feats if "2026" not in c]
y_pre = u.has_sinkhole_2020_2025.to_numpy(int)
y26 = u.has_sinkhole_2026.to_numpy(int)
grp = u.spatial_block_id.to_numpy()
centro = -u.dist_centro_m.to_numpy()

# Sentinel-2 2020 corregido (mismo resumen por celda que la fase 3)
# Sin las variables de 2026, las únicas de Sentinel-2 que quedan son NDVI y NDBI de 2020; en v se cambian por las
# corregidas. Para cada celda se promedian los píxeles de 20 m que caen dentro
meta = json.load(open(REPO + "/data/processed/rasters/rasters_metadata.json", encoding="utf-8"))
res_m, (alto, ancho) = meta["resolution_m"], meta["shape"]
r0 = np.floor(u.grid_row.values * 250 / res_m).astype(int)
r1 = np.minimum(alto, np.ceil((u.grid_row.values + 1) * 250 / res_m).astype(int))
c0 = np.floor(u.grid_col.values * 250 / res_m).astype(int)
c1 = np.minimum(ancho, np.ceil((u.grid_col.values + 1) * 250 / res_m).astype(int))
v = u.copy()
for col, capa in (("ndvi_2020_mean", "ndvi_2020"), ("ndbi_2020_mean", "ndbi_2020")):
    arr = rasterio.open(AQUI.parent / "s2_corregido" / f"{capa}.tif").read(1).astype("float32")
    med = np.full(len(u), np.nan, "float32")
    for i in range(len(u)):
        w = arr[r0[i]:r1[i], c0[i]:c1[i]]
        w = w[np.isfinite(w)]
        if w.size:
            med[i] = w.mean()
    v[col] = med


def shap(df, cols, yv):
    # TreeSHAP de LightGBM como en la fase 4, pero con las etiquetas que se le pasen (aquí, solo 2020–2025).
    # Devuelve el % de la importancia por factor y las 9 variables más influyentes
    m = tp.build_models()["LightGBM_Reg"]
    X = df[cols].to_numpy("float32")
    m.fit(X, yv)
    ct = m.named_steps["clf"].predict(m.named_steps["imp"].transform(X), pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(ct).mean(0), index=cols)
    pct = (100 * imp.groupby(tp.feature_pillar).sum() / imp.sum()).round(1).to_dict()
    return pct, imp.sort_values(ascending=False).index[:9].tolist()


out = {}
print("== 1) TreeSHAP sin variables de 2026, entrenado con 2020–2025 ==")
for nombre, df in (("Carlos", u), ("Corregido", v)):
    pct, top = shap(df, pre, y_pre)
    out[f"shap_temporal_{nombre}"] = {"pilares": pct, "top9": top}
    print(f"  {nombre:<10s} {pct}\n      top 9: {top}")

print("\n== 2) PR-AUC 2026 ==")
# Riesgo de 2026 del RF entrenado con 2020–2025
m = tp.build_models()["RandomForest_Reg"]
m.fit(u[pre].to_numpy("float32"), y_pre)
p26 = m.predict_proba(u[pre].to_numpy("float32"))[:, 1]
# 2,000 muestras bootstrap con bloques de 4 km: PR-AUC del RF, de la cercanía al centro y su diferencia
rng = np.random.default_rng(42)
ub = np.unique(grp)
idx_b = {b: np.flatnonzero(grp == b) for b in ub}
dif, pr_rf, pr_c = [], [], []
for _ in range(2000):
    i = np.concatenate([idx_b[b] for b in rng.choice(ub, len(ub))])
    if y26[i].sum() == 0:
        continue
    a, b = average_precision_score(y26[i], p26[i]), average_precision_score(y26[i], centro[i])
    pr_rf.append(a); pr_c.append(b); dif.append(a - b)
# Si el intervalo de la diferencia incluye el cero, no se puede decir que el RF sea mejor en PR-AUC
out["pr_auc_2026"] = {"rf": average_precision_score(y26, p26), "centro": average_precision_score(y26, centro),
                      "ic_rf": np.percentile(pr_rf, [2.5, 97.5]).tolist(), "ic_centro": np.percentile(pr_c, [2.5, 97.5]).tolist(),
                      "dif": float(np.mean(dif)), "ic_dif": np.percentile(dif, [2.5, 97.5]).tolist(), "prevalencia": float(y26.mean())}
print(f"  RF {out['pr_auc_2026']['rf']:.4f} {out['pr_auc_2026']['ic_rf']} | centro {out['pr_auc_2026']['centro']:.4f} "
      f"{out['pr_auc_2026']['ic_centro']} | dif IC {out['pr_auc_2026']['ic_dif']} | prevalencia {y26.mean():.4f}")

# Cuántas celdas tienen socavón en cada periodo, cuántas en los dos y cuántas son nuevas en 2026
print("\n== 3) Conteo de celdas ==")
ambas = int(((y_pre == 1) & (y26 == 1)).sum())
out["celdas"] = {"total": int(u.has_sinkhole.sum()), "2020_2025": int(y_pre.sum()), "2026": int(y26.sum()), "en_ambos": ambas,
                 "nuevas_2026": int(((y26 == 1) & (y_pre == 0)).sum()), "prevalencia_total": float(u.has_sinkhole.mean())}
print(" ", out["celdas"])
json.dump(out, open(AQUI / "resultados" / "shap_temporal.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
