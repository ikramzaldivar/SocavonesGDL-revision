"""Figuras del artículo de IGARSS 2027 (en inglés), con la calibración de Sentinel-2 corregida.

Figura 1 (dos columnas): (a) área de estudio con los socavones sobre Sentinel-2; (b) riesgo del Random Forest entrenado
con 2020–2025 (sin variables de 2026) y los socavones de 2026, que el modelo no vio.
Figura 2 (una columna): (a) peso de cada factor con TreeSHAP, con todos los años y sin imágenes de 2026;
(b) captura en el 20 % de mayor riesgo dentro de cada anillo de distancia a la Catedral.
Necesita: celdas_corregidas.parquet y resultados/igarss_numeros.json (de igarss_numeros.py) e internet (imagen de fondo).
Produce: resultados/igarss_fig1.png y resultados/igarss_fig2.png.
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


# ---------- Figura 1 ----------
sat = satelite(B, 20)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.85), dpi=300)
ax[0].imshow(sat * 0.85, extent=(B[0], B[2], B[1], B[3]))
dominio.boundary.plot(ax=ax[0], color="#FFD23F", linewidth=0.8)
ax[0].scatter(antes.geometry.x, antes.geometry.y, s=9, color="#4A8FD6", edgecolor="white", linewidth=0.4, zorder=4)
ax[0].scatter(en26.geometry.x, en26.geometry.y, s=9, color="#E86830", edgecolor="white", linewidth=0.4, zorder=5)
ejes(ax[0])
ax[0].legend(handles=[Line2D([], [], color="#FFD23F", lw=1, label="Urban study domain (13,689 cells)"),
                      Line2D([], [], marker="o", ls="", color="#4A8FD6", mec="white", ms=4, label=f"Sinkholes 2020–2025 (n = {len(antes)})"),
                      Line2D([], [], marker="o", ls="", color="#E86830", mec="white", ms=4, label=f"Sinkholes 2026 (n = {len(en26)})")],
             loc="upper left", fontsize=6.5, framealpha=0.9, borderpad=0.5)
ax[0].text(B[2] - 600, B[1] + 600, "Sentinel-2 L2A, 20 Feb 2026", ha="right", va="bottom", fontsize=6, color="white")
ax[0].set_title("(a)", fontsize=8, loc="left")
v[rk <= 0.8].plot(ax=ax[1], color="#E4E0DA", linewidth=0)
v[(rk > 0.8) & (rk <= 0.9)].plot(ax=ax[1], color="#F2A65A", linewidth=0)
v[rk > 0.9].plot(ax=ax[1], color="#B5361C", linewidth=0)
ax[1].scatter(en26.geometry.x, en26.geometry.y, s=10, color="#1E1C22", edgecolor="white", linewidth=0.5, zorder=5)
ejes(ax[1], izquierda=False)
ax[1].legend(handles=[Patch(color="#B5361C", label="Top 10% risk cells"), Patch(color="#F2A65A", label="Next 10% (top 20%)"),
                      Patch(color="#E4E0DA", label="Other urban cells"),
                      Line2D([], [], marker="o", ls="", color="#1E1C22", mec="white", ms=4, label="2026 sinkholes (unseen)")],
             loc="upper left", fontsize=6.5, framealpha=0.9, borderpad=0.5)
ax[1].set_title("(b)", fontsize=8, loc="left")
ax[1].set_ylabel("")
fig.tight_layout(w_pad=0.6)
fig.savefig(OUT / "igarss_fig1.png", dpi=300)
plt.close(fig)

# ---------- Figura 2 ----------
FAC = [("Uso de suelo y densificación", "Land use"), ("Inundaciones y topografía", "Flood & terrain"),
       ("Presión sobre el drenaje", "Drainage")]
COL = {"Land use": "#E86830", "Flood & terrain": "#4A8FD6", "Drainage": "#2A9D8F"}
fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.35), dpi=300, gridspec_kw={"width_ratios": [1, 1.25]})
# (a) % de |SHAP| por factor en dos modelos
etq = ["All\nyears", "2020–25\nonly"]
for j, clave in enumerate(("shap_todos", "shap_pre2026")):
    base = 0
    for f, nombre in FAC:
        val = N["factores"][clave]["pct"][f]
        ax[0].bar(j, val, bottom=base, color=COL[nombre], width=0.6, edgecolor="white", lw=0.5, label=nombre if j == 0 else None)
        ax[0].text(j, base + val / 2, f"{val:.0f}", ha="center", va="center", fontsize=7, color="white", fontweight="bold")
        base += val
ax[0].set_xticks([0, 1], etq, fontsize=7)
ax[0].set_xlim(-0.55, 1.55)
ax[0].set_ylabel("Share of mean |SHAP| (%)")
ax[0].set_ylim(0, 100)
ax[0].legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=0.9,
             columnspacing=0.5, handletextpad=0.3)
ax[0].text(-0.42, -0.2, "(a)", transform=ax[0].transAxes, fontsize=8, fontweight="bold")
# (b) captura en el 20 % dentro de cada anillo: modelo contra cercanía al centro
an = N["anillos"]["por_anillo"]
xs = np.arange(len(an))
ax[1].bar(xs - 0.2, [100 * d["RF_top20"] for d in an.values()], 0.4, color="#B5361C", label="RF")
ax[1].bar(xs + 0.2, [100 * d["centro_top20"] for d in an.values()], 0.4, color="#9A938A", label="Distance")
ax[1].axhline(20, ls="--", lw=0.7, color="#333", label="Random")
ax[1].set_xticks(xs, [f"{k.replace('-', '–')}\n({d['n26']})" for k, d in an.items()], fontsize=7)
ax[1].set_xlabel("Ring (km) and 2026 cells", fontsize=7)
ax[1].set_ylabel("2026 cells in top 20% (%)")
ax[1].set_ylim(0, 100)
ax[1].legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=0.9,
             columnspacing=0.6, handletextpad=0.3)
ax[1].text(-0.36, -0.2, "(b)", transform=ax[1].transAxes, fontsize=8, fontweight="bold")
fig.tight_layout(w_pad=0.6)
fig.savefig(OUT / "igarss_fig2.png", dpi=300)
plt.close(fig)
print("ok", OUT / "igarss_fig1.png", OUT / "igarss_fig2.png")
