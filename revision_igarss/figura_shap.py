"""Figura 7 del documento final: TreeSHAP del LightGBM de la fase 4 (2020–2026, datos base), con letra más grande y
"factor" en lugar de "pilar causal". Mismo cálculo que save_plots() de src/04_train_predict.py.

Panel izquierdo: las 15 variables que más mueven el riesgo estimado, con el color de su factor.
Panel derecho: % de la importancia total que corresponde a cada factor.
Produce: fig_shap_es.png en Entrega_final/resultados.
"""
import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Mismos modelos, nombres en español de las variables y factores de la fase 4 (src/04_train_predict.py)
AQUI = Path(__file__).resolve().parent
REPO = str(AQUI.parent)
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
SALIDA = Path(r"C:\Users\ikram\OneDrive\Escritorio\9no Semestre\Laboratorio de Desarrollo\Entrega_final\resultados")

# LightGBM entrenado con todas las celdas urbanas y las 32 variables, como en la fase 4
g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True)
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
m = tp.build_models()["LightGBM_Reg"]
X = u[feats].to_numpy("float32")
m.fit(X, u.has_sinkhole.to_numpy(int))
# Valores SHAP de cada celda y variable (la última columna es el valor base y se quita)
ct = m.named_steps["clf"].predict(m.named_steps["imp"].transform(X), pred_contrib=True)[:, :-1]
# Importancia de cada variable = promedio del valor absoluto de SHAP; luego se suma por factor
media = pd.Series(np.abs(ct).mean(0), index=feats).sort_values(ascending=False)
pct = 100 * media.groupby(tp.feature_pillar).sum() / media.sum()
print("Pesos por factor:", pct.round(1).to_dict())

# Nombres cortos (en dos renglones) y un color por factor
NOMBRE = {"Uso de suelo y densificación": "Uso de suelo y\ndensificación", "Inundaciones y topografía": "Inundación y\ntopografía",
          "Presión sobre el drenaje": "Presión del\ndrenaje"}
COLOR = {"Uso de suelo y densificación": "#e76f51", "Inundaciones y topografía": "#1d70b8", "Presión sobre el drenaje": "#2a9d8f"}
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
fig, ax = plt.subplots(1, 2, figsize=(12, 4.96), dpi=200, gridspec_kw={"width_ratios": [1.7, 1]})
# Panel izquierdo: 15 variables más influyentes (se ordenan de menor a mayor para que la mayor quede arriba)
top = media.head(15).sort_values()
ax[0].barh([tp.LABELS_ES.get(c, c) for c in top.index], top.values, color=[COLOR[tp.feature_pillar(c)] for c in top.index],
           edgecolor="#333", lw=0.5)
ax[0].set_title("Las 15 variables más influyentes", fontweight="bold")
ax[0].set_xlabel("Impacto medio absoluto en el riesgo (|SHAP|)")
ax[0].grid(axis="x", linestyle="--", alpha=0.5)
# Panel derecho: % por factor, con el valor escrito al final de cada barra
orden = pct.sort_values()
barras = ax[1].barh([NOMBRE[k] for k in orden.index], orden.values, color=[COLOR[k] for k in orden.index], edgecolor="#333", lw=0.5)
for b, v in zip(barras, orden.values):
    ax[1].text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.1f} %", va="center", fontweight="bold")
ax[1].set_title("Aporte relativo por factor", fontweight="bold")
ax[1].set_xlabel("% de la importancia total")
# Se deja espacio a la derecha para que quepa el texto de la barra más larga
ax[1].set_xlim(0, orden.max() * 1.28)
ax[1].grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
fig.savefig(SALIDA / "fig_shap_es.png", bbox_inches="tight")
print("ok", SALIDA / "fig_shap_es.png")
