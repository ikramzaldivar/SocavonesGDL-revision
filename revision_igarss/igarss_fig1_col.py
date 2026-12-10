"""Figura 1 del artículo de IGARSS 2027 a una sola columna (3.3 pulgadas), para el formato a dos columnas.

Mismo contenido que la Figura 1 de igarss_figuras.py: (a) socavones sobre Sentinel-2; (b) riesgo del RF entrenado
con 2020–2025 y los socavones de 2026. Se dibuja al tamaño de impresión para que las letras queden en 6–7 pt.
Necesita: celdas_corregidas.parquet e internet (imagen de fondo).
Produce: resultados/igarss_fig1_col.png.
"""
import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pystac_client
import rasterio
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

AQUI = Path(__file__).resolve().parent
REPO = str(AQUI.parent)
OUT = AQUI / "resultados"
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
N = json.load(open(OUT / "igarss_numeros.json", encoding="utf-8"))

# Letra Times, como el texto del artículo; 8 pt es legible al tamaño de impresión
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.linewidth": 0.6})

# Celdas (geometría de la malla + variables corregidas) y socavones en UTM 13N
g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
geo = g[g.is_urban_domain == 1][["cell_id", "geometry"]]
v = geo.merge(pd.read_parquet(AQUI / "celdas_corregidas.parquet").drop(columns="geometry", errors="ignore"), on="cell_id")
dominio = geo.dissolve()
s = gpd.read_parquet(REPO + "/data/processed/sinkholes_clean.parquet").to_crs(32613)
antes, en26 = s[s.anio < 2026], s[s.anio == 2026]

# Riesgo de la prueba temporal: RF entrenado con 2020–2025 y las 24 variables sin 2026
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
pre = [k for k in feats if "2026" not in k]
m = tp.build_models()["RandomForest_Reg"]
X = v[pre].to_numpy("float32")
m.fit(X, v.has_sinkhole_2020_2025.to_numpy(int))
v["riesgo"] = m.predict_proba(X)[:, 1]
rk = v.riesgo.rank(pct=True, method="first")

# Recuadro: zona urbana más 1.5 km de margen, redondeado al kilómetro
x0, y0, x1, y1 = dominio.total_bounds
B = (np.floor((x0 - 1500) / 1000) * 1000, np.floor((y0 - 1500) / 1000) * 1000,
     np.ceil((x1 + 1500) / 1000) * 1000, np.ceil((y1 + 1500) / 1000) * 1000)


def satelite(bounds, res):
    # Imagen a color de las dos teselas de Sentinel-2 del 20 de febrero de 2026, recortada al recuadro
    cat = pystac_client.Client.open("https://earth-search.aws.element84.com/v1").get_collection("sentinel-2-l2a")
    hrefs = [cat.get_item(i).assets["visual"].href for i in ("S2B_13QFC_20260220_0_L2A", "S2B_13QFD_20260220_0_L2A")]
    w, h = int((bounds[2] - bounds[0]) / res), int((bounds[3] - bounds[1]) / res)
    tr = from_bounds(*bounds, w, h)
    acc = np.zeros((3, h, w), "float32")
    for href in hrefs:
        with rasterio.open(href) as src, WarpedVRT(src, crs="EPSG:32613", transform=tr, width=w, height=h,
                                                   resampling=Resampling.average, nodata=0) as vrt:
            a = vrt.read().astype("float32")
        acc = np.where(acc.sum(0) == 0, a, acc)  # la segunda tesela rellena lo que falta
    img = np.moveaxis(acc, 0, -1)
    lo, hi = np.percentile(img[img > 0], 1), np.percentile(img[img > 0], 99.5)
    return np.clip((img - lo) / (hi - lo), 0, 1)


def ejes(ax, izquierda=True):
    # Ejes en km cada 10 km, barra de 5 km y flecha norte
    ax.set_xlim(B[0], B[2])
    ax.set_ylim(B[1], B[3])
    ax.set_aspect("equal")
    xt = np.arange(np.ceil(B[0] / 10000) * 10000, B[2], 10000)
    yt = np.arange(np.ceil(B[1] / 10000) * 10000, B[3], 10000)
    ax.set_xticks(xt, [f"{t / 1000:.0f}" for t in xt])
    ax.set_yticks(yt, [f"{t / 1000:.0f}" for t in yt] if izquierda else [], rotation=90, va="center")
    ax.set_xlabel("Easting (km, UTM 13N)")
    if izquierda:
        ax.set_ylabel("Northing (km, UTM 13N)")
    bx, by = B[0] + 2000, B[1] + 2000
    ax.plot([bx, bx + 5000], [by, by], color="black", lw=2.5, solid_capstyle="butt")
    ax.plot([bx, bx + 5000], [by, by], color="white", lw=1.2, solid_capstyle="butt", dashes=(4.6, 4.6))
    ax.text(bx + 2500, by + 700, "5 km", ha="center", va="bottom", fontsize=7, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8))
    nx, ny = B[2] - 2500, B[3] - 5500
    ax.annotate("N", xy=(nx, ny + 3000), xytext=(nx, ny), ha="center", fontsize=8, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1))


# ---------- Figura 1 a una columna ----------
plt.rcParams.update({"font.size": 6})
sat = satelite(B, 20)
fig, ax = plt.subplots(1, 2, figsize=(3.3, 2.3), dpi=300)
ax[0].imshow(sat * 0.85, extent=(B[0], B[2], B[1], B[3]))
dominio.boundary.plot(ax=ax[0], color="#FFD23F", linewidth=0.5)
ax[0].scatter(antes.geometry.x, antes.geometry.y, s=4, color="#4A8FD6", edgecolor="white", linewidth=0.25, zorder=4)
ax[0].scatter(en26.geometry.x, en26.geometry.y, s=4, color="#E86830", edgecolor="white", linewidth=0.25, zorder=5)
v[rk <= 0.8].plot(ax=ax[1], color="#E4E0DA", linewidth=0)
v[(rk > 0.8) & (rk <= 0.9)].plot(ax=ax[1], color="#F2A65A", linewidth=0)
v[rk > 0.9].plot(ax=ax[1], color="#B5361C", linewidth=0)
ax[1].scatter(en26.geometry.x, en26.geometry.y, s=4, color="#1E1C22", edgecolor="white", linewidth=0.25, zorder=5)
for k, a in enumerate(ax):
    a.set_xlim(B[0], B[2]); a.set_ylim(B[1], B[3]); a.set_aspect("equal")
    a.set_xticks([]); a.set_yticks([]); a.set_xlabel(""); a.set_ylabel("")
    bx, by = B[0] + 1500, B[1] + 1500
    a.plot([bx, bx + 5000], [by, by], color="black", lw=2, solid_capstyle="butt")
    a.plot([bx, bx + 5000], [by, by], color="white", lw=0.9, solid_capstyle="butt", dashes=(3.2, 3.2))
    a.text(bx + 2500, by + 600, "5 km", ha="center", va="bottom", fontsize=5.5, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
    nx, ny = B[2] - 2000, B[3] - 5000
    a.annotate("N", xy=(nx, ny + 2800), xytext=(nx, ny), ha="center", fontsize=6, fontweight="bold",
               arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8))
    a.set_title("(a)" if k == 0 else "(b)", fontsize=7, loc="left", pad=2)
ax[0].legend(handles=[Line2D([], [], color="#FFD23F", lw=1, label="Urban domain"),
                      Line2D([], [], marker="o", ls="", color="#4A8FD6", mec="white", ms=3, label=f"2020–2025 (n = {len(antes)})"),
                      Line2D([], [], marker="o", ls="", color="#E86830", mec="white", ms=3, label=f"2026 (n = {len(en26)})")],
             loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=5.5, frameon=False, ncol=1, handlelength=1.2,
             borderaxespad=0.2, labelspacing=0.3)
ax[1].legend(handles=[Patch(color="#B5361C", label="Top 10% risk"), Patch(color="#F2A65A", label="Next 10% (top 20%)"),
                      Line2D([], [], marker="o", ls="", color="#1E1C22", mec="white", ms=3, label="2026 sinkholes (unseen)")],
             loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=5.5, frameon=False, ncol=1, handlelength=1.2,
             borderaxespad=0.2, labelspacing=0.3)
fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.17, wspace=0.05)
fig.savefig(OUT / "igarss_fig1_col.png", dpi=300)
print("ok", OUT / "igarss_fig1_col.png")
