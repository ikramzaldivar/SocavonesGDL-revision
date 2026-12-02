"""Mapa de riesgo de la validación temporal: RF entrenado con 2020–2025 y probado con los socavones de 2026.

Qué hace: entrena el Random Forest de la fase 4 solo con los socavones de 2020–2025 y sin las variables de 2026,
calcula el riesgo de cada celda, marca el 20 % de celdas con más riesgo y cuenta cuántos socavones de 2026 cayeron ahí.
Produce: riesgo_temporal_rf.parquet, que usa figuras.py para dibujar el mapa.
"""
import importlib.util
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np

# Mismos modelos y funciones de la fase 4 (src/04_train_predict.py), cargados como módulo "tp"
REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

full = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = full[full.is_urban_domain == 1].copy().reset_index(drop=True)
feats = [c for c in full.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
# Se quitan las variables de 2026: el modelo no debe ver imágenes del mismo año que quiere predecir
pre = [c for c in feats if "2026" not in c]
print("variables", len(feats), "pre-2026", len(pre))

X = u[pre].to_numpy("float32")
y = u.has_sinkhole_2020_2025.to_numpy(int)
y26 = u.has_sinkhole_2026.to_numpy(int)
m = tp.build_models()
print(list(m))
# Toma el Random Forest de entre los modelos de la fase 4
rf = m[[k for k in m if "RF" in k or "Forest" in k][0]]
rf.fit(X, y)
p = rf.predict_proba(X)[:, 1]
# Captura: % de celdas con socavón en 2026 que quedan dentro del 20 % (y del 10 %) de mayor riesgo
print("captura top20", tp.capture_at_k(y26, p, 0.2), "top10", tp.capture_at_k(y26, p, 0.1))

# Marca el 20 % de celdas con mayor riesgo (ordenadas de mayor a menor)
n20 = int(round(len(p) * 0.2))
top = np.zeros(len(p), bool)
top[np.argsort(p)[::-1][:n20]] = True
# Se cuenta por celdas y también por socavones (una celda puede tener varios)
print("celdas 2026", y26.sum(), "en top20", (y26.astype(bool) & top).sum(),
      "| socavones 2026 en top20", int(u.sinkhole_count_2026[top].sum()), "de", int(u.sinkhole_count_2026.sum()))

u["p_temporal"] = p
u["top20"] = top
u[["cell_id", "p_temporal", "top20", "has_sinkhole_2026", "geometry"]].to_parquet("riesgo_temporal_rf.parquet")
