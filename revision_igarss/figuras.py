"""Figuras del artículo en español e inglés: área de estudio y mapa de riesgo de la validación temporal.

1) Área de estudio: imagen de Sentinel-2 del 20 de febrero de 2026 de fondo, el borde de la zona urbana y los
   socavones de 2020–2025 (azul) y de 2026 (naranja).
2) Riesgo temporal: celdas coloreadas según el riesgo del RF entrenado con 2020–2025 (10 % más alto, siguiente
   10 % y resto), con los socavones de 2026 encima.
Necesita: riesgo_temporal_rf.parquet (de temporal.py) e internet (descarga la imagen de Earth Search).
Produce: resultados/fig_area_estudio_{es,en}.png y resultados/fig_riesgo_temporal_{es,en}.png.
"""
import geopandas as gpd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pystac_client
import rasterio
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

REPO = str(Path(__file__).resolve().parents[1])
OUT = str(Path(__file__).resolve().parent / "resultados")

# Letra y grosores pensados para una columna del formato IEEE
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6})

# Zona urbana como un solo polígono, socavones (en UTM 13N) y riesgo de temporal.py
g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1]
dominio = u.dissolve()
s = gpd.read_parquet(REPO + "/data/processed/sinkholes_clean.parquet").to_crs(32613)
r = gpd.read_parquet("riesgo_temporal_rf.parquet")

# Recuadro del mapa: los límites de la zona urbana más 1.5 km de margen, redondeados al kilómetro
x0, y0, x1, y1 = dominio.total_bounds
m = 1500
B = (np.floor((x0 - m) / 1000) * 1000, np.floor((y0 - m) / 1000) * 1000,
     np.ceil((x1 + m) / 1000) * 1000, np.ceil((y1 + m) / 1000) * 1000)

# Textos de las figuras en los dos idiomas
TXT = {
    "es": dict(este="Este (km, UTM 13N)", norte="Norte (km, UTM 13N)", dom="Zona urbana analizada",
               s1="Socavones 2020–2025 (n = 74)", s2="Socavones 2026 (n = 55)",
               t10="10 % de celdas con más riesgo", t20="Siguiente 10 % (hasta el 20 %)", resto="Resto de celdas urbanas",
               p26="Socavones 2026 (no vistos por el modelo)", sat="Imagen: Sentinel-2 L2A, 20-feb-2026"),
    "en": dict(este="Easting (km, UTM 13N)", norte="Northing (km, UTM 13N)", dom="Urban study domain",
               s1="Sinkholes 2020–2025 (n = 74)", s2="Sinkholes 2026 (n = 55)",
               t10="Top 10% risk cells", t20="Next 10% (up to top 20%)", resto="Other urban cells",
               p26="2026 sinkholes (unseen by the model)", sat="Image: Sentinel-2 L2A, 20 Feb 2026"),
}


def satelite(bounds, res):
    # Descarga la imagen a color ("visual") de las dos teselas de Sentinel-2 que cubren la ciudad y la recorta al
    # recuadro con píxeles de "res" metros
    cat = pystac_client.Client.open("https://earth-search.aws.element84.com/v1").get_collection("sentinel-2-l2a")
    hrefs = [cat.get_item(i).assets["visual"].href for i in ("S2B_13QFC_20260220_0_L2A", "S2B_13QFD_20260220_0_L2A")]
    w, h = int((bounds[2] - bounds[0]) / res), int((bounds[3] - bounds[1]) / res)
    tr = from_bounds(*bounds, w, h)
    acc = np.zeros((3, h, w), "float32")
    for href in hrefs:
        with rasterio.open(href) as src, WarpedVRT(src, crs="EPSG:32613", transform=tr, width=w, height=h,
                                                   resampling=Resampling.average, nodata=0) as v:
            a = v.read().astype("float32")
        # La segunda tesela solo rellena los píxeles que la primera dejó vacíos
        acc = np.where(acc.sum(0) == 0, a, acc)
    img = np.moveaxis(acc, 0, -1)
    # Ajuste de brillo: el 1 % más oscuro queda negro y el 0.5 % más claro, blanco
    lo, hi = np.percentile(img[img > 0], 1), np.percentile(img[img > 0], 99.5)
    return np.clip((img - lo) / (hi - lo), 0, 1)


def ejes(ax, t):
    # Ejes en km cada 10 km, barra de escala y flecha del norte, iguales en las dos figuras
    ax.set_xlim(B[0], B[2])
    ax.set_ylim(B[1], B[3])
    ax.set_aspect("equal")
    xt = np.arange(np.ceil(B[0] / 10000) * 10000, B[2], 10000)
    yt = np.arange(np.ceil(B[1] / 10000) * 10000, B[3], 10000)
    ax.set_xticks(xt, [f"{v / 1000:.0f}" for v in xt])
    ax.set_yticks(yt, [f"{v / 1000:.0f}" for v in yt], rotation=90, va="center")
    ax.set_xlabel(t["este"])
    ax.set_ylabel(t["norte"])
    # Barra de escala de 5 km y flecha norte
    bx, by = B[0] + 2000, B[1] + 2000
    ax.plot([bx, bx + 5000], [by, by], color="black", lw=2.5, solid_capstyle="butt")
    ax.plot([bx, bx + 5000], [by, by], color="white", lw=1.2, solid_capstyle="butt", dashes=(4.6, 4.6))
    ax.text(bx + 2500, by + 700, "5 km", ha="center", va="bottom", fontsize=7,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8))
    nx, ny = B[2] - 2500, B[3] - 5500
    ax.annotate("N", xy=(nx, ny + 3000), xytext=(nx, ny), ha="center", fontsize=8, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1))


# Imagen de fondo con píxeles de 20 m, y socavones separados por periodo (se comprueba que sean 74 y 55)
sat = satelite(B, 20)
antes, en26 = s[s.anio < 2026], s[s.anio == 2026]
assert len(antes) == 74 and len(en26) == 55

for lang, t in TXT.items():
    # Figura: área de estudio
    fig, ax = plt.subplots(figsize=(3.5, 3.9), dpi=300)
    # La imagen se oscurece un poco (× 0.85) para que resalten los puntos
    ax.imshow(sat * 0.85, extent=(B[0], B[2], B[1], B[3]))
    dominio.boundary.plot(ax=ax, color="#FFD23F", linewidth=0.8)
    ax.scatter(antes.geometry.x, antes.geometry.y, s=9, color="#4A8FD6", edgecolor="white", linewidth=0.4, zorder=4)
    ax.scatter(en26.geometry.x, en26.geometry.y, s=9, color="#E86830", edgecolor="white", linewidth=0.4, zorder=5)
    ejes(ax, t)
    ax.legend(handles=[Line2D([], [], color="#FFD23F", lw=1, label=t["dom"]),
                       Line2D([], [], marker="o", ls="", color="#4A8FD6", mec="white", ms=4, label=t["s1"]),
                       Line2D([], [], marker="o", ls="", color="#E86830", mec="white", ms=4, label=t["s2"])],
              loc="upper left", fontsize=6.5, framealpha=0.9, borderpad=0.5)
    ax.text(B[2] - 600, B[1] + 600, t["sat"], ha="right", va="bottom", fontsize=5.5, color="white")
    fig.tight_layout()
    fig.savefig(OUT + f"/fig_area_estudio_{lang}.png", dpi=300)
    plt.close(fig)

    # Figura: riesgo del modelo temporal (entrenado 2020–2025) y socavones 2026
    # Percentil de riesgo de cada celda: > 0.9 es el 10 % más alto; de 0.8 a 0.9, el siguiente 10 %
    rk = r.p_temporal.rank(pct=True, method="first")
    fig, ax = plt.subplots(figsize=(3.5, 3.9), dpi=300)
    r[rk <= 0.8].plot(ax=ax, color="#E4E0DA", linewidth=0)
    r[(rk > 0.8) & (rk <= 0.9)].plot(ax=ax, color="#F2A65A", linewidth=0)
    r[rk > 0.9].plot(ax=ax, color="#B5361C", linewidth=0)
    ax.scatter(en26.geometry.x, en26.geometry.y, s=10, color="#1E1C22", edgecolor="white", linewidth=0.5, zorder=5)
    ejes(ax, t)
    ax.legend(handles=[Patch(color="#B5361C", label=t["t10"]), Patch(color="#F2A65A", label=t["t20"]),
                       Patch(color="#E4E0DA", label=t["resto"]),
                       Line2D([], [], marker="o", ls="", color="#1E1C22", mec="white", ms=4, label=t["p26"])],
              loc="upper left", fontsize=6.5, framealpha=0.9, borderpad=0.5)
    fig.tight_layout()
    fig.savefig(OUT + f"/fig_riesgo_temporal_{lang}.png", dpi=300)
    plt.close(fig)
print("listo")
