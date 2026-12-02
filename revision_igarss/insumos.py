"""Construye por celda: calles de OSM, distancia al centro y relieve con FABDEM (terreno sin edificios).

Qué hace: agrega a cada celda urbana de 250 m datos que el modelo original no tiene y que sirven para las pruebas
de la revisión:
  - kilómetros de calles y de vías principales (OpenStreetMap), para controlar el sesgo de reporte: donde hay más
    calles hay más gente que ve y reporta un socavón;
  - distancia a la Catedral, que se usa como línea base ("¿basta con saber qué tan céntrica es la celda?");
  - elevación, pendiente y TPI calculados con FABDEM, un modelo de elevación al que se le quitaron edificios y
    árboles, para comparar con el Copernicus GLO-30 que usa la fase 2.
Necesita: data/processed/ (fases 1 a 3), osm_calles.json y N20W104_FABDEM.tif en esta carpeta (ver README.md).
Produce: insumos_celda.parquet, que leen casi todos los demás scripts de esta carpeta.
"""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from shapely.geometry import LineString, Point

# Malla de 250 m de la fase 3; solo se usan las celdas dentro de la zona urbana
REPO = str(Path(__file__).resolve().parents[1])
g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True)
print("crs malla", u.crs)

# ---------- Calles de OSM ----------
# Cada calle de OSM trae una etiqueta "highway" con su tipo; estas son las que se consideran vías principales
PRINCIPALES = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link", "secondary_link"}
els = json.load(open("osm_calles.json", encoding="utf-8"))["elements"]
# Convierte cada calle (lista de puntos lon/lat) en una línea y anota si es vía principal
filas = [(e["tags"]["highway"] in PRINCIPALES, LineString([(p["lon"], p["lat"]) for p in e["geometry"]]))
         for e in els if e["type"] == "way" and len(e.get("geometry", [])) > 1]
# Pasa las líneas al mismo sistema de coordenadas de la malla (UTM 13N, en metros)
calles = gpd.GeoDataFrame({"principal": [f[0] for f in filas]}, geometry=[f[1] for f in filas], crs=4326).to_crs(u.crs)
print("tramos OSM", len(calles), "principales", int(calles.principal.sum()))

# Corta las calles con los bordes de las celdas y suma los kilómetros que caen dentro de cada una
pedazos = gpd.overlay(calles, u[["cell_id", "geometry"]], how="intersection", keep_geom_type=True)
pedazos["km"] = pedazos.length / 1000
largo = pedazos.groupby("cell_id").km.sum()
largo_p = pedazos[pedazos.principal].groupby("cell_id").km.sum()
# Las celdas sin calles quedan con 0 km
u["calles_km"] = u.cell_id.map(largo).fillna(0.0)
u["vias_principales_km"] = u.cell_id.map(largo_p).fillna(0.0)
# Distancia del centro de cada celda a la vía principal más cercana
centros = u.geometry.centroid
u["dist_via_principal_m"] = centros.distance(calles[calles.principal].union_all())

# Catedral de Guadalajara como centro de la ciudad
centro = gpd.GeoSeries([Point(-103.3475, 20.6767)], crs=4326).to_crs(u.crs).iloc[0]
u["dist_centro_m"] = centros.distance(centro)

# ---------- Relieve con FABDEM sobre la misma malla de 20 m de Carlos ----------
# Se lee la cuadrícula de 20 m que usó la fase 2 (origen, tamaño de píxel y número de filas y columnas)
meta = json.load(open(REPO + "/data/processed/rasters/rasters_metadata.json", encoding="utf-8"))
res, _, x0, _, _, y0 = meta["transform"]
alto, ancho = meta["shape"]
dst_tr = rasterio.transform.from_origin(x0, y0, res, res)
# FABDEM viene a 30 m y en grados; se reproyecta a esa cuadrícula de 20 m (interpolación bilineal)
dem = np.full((alto, ancho), np.nan, "float32")
with rasterio.open("N20W104_FABDEM.tif") as src:
    reproject(rasterio.band(src, 1), dem, dst_transform=dst_tr, dst_crs=meta["crs"],
              resampling=Resampling.bilinear, dst_nodata=np.nan)

# Mismo cálculo que build_dem_derivatives de la fase 2
# Pendiente en grados a partir del cambio de altura en x y en y
gy, gx = np.gradient(dem, res)
pendiente = np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")
# TPI = altura del píxel menos la altura promedio en una ventana de ~500 m (tamaño impar en píxeles)
win = max(3, int(round(500.0 / res)) | 1)
pad = win // 2
# Los huecos sin dato se rellenan con la mediana solo para poder promediar la ventana
lleno = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
# Promedio de cada ventana con una suma acumulada en 2D (mucho más rápido que recorrer ventana por ventana)
csum = np.pad(np.pad(lleno, pad, mode="edge"), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
media = (csum[win:, win:] - csum[:-win, win:] - csum[win:, :-win] + csum[:-win, :-win]) / float(win * win)
tpi = np.where(np.isfinite(dem), dem - media, np.nan).astype("float32")

# Mismo resumen por celda que la fase 3
# Para cada celda de 250 m se calcula qué filas (r0 a r1) y columnas (c0 a c1) del ráster de 20 m le tocan
c = 250.0
r0 = np.floor(u.grid_row.values * c / res).astype(int)
r1 = np.minimum(alto, np.ceil((u.grid_row.values + 1) * c / res).astype(int))
c0 = np.floor(u.grid_col.values * c / res).astype(int)
c1 = np.minimum(ancho, np.ceil((u.grid_col.values + 1) * c / res).astype(int))
# Por celda: el promedio de los píxeles y, en pendiente y TPI, además un percentil extremo
# (p90 = las partes más empinadas, p10 = los bajos más marcados)
for nombre, arr, q in (("dem_elevation", dem, None), ("slope_deg", pendiente, 90), ("tpi_local", tpi, 10)):
    med = np.full(len(u), np.nan, "float32")
    pq = np.full(len(u), np.nan, "float32")
    for i in range(len(u)):
        v = arr[r0[i]:r1[i], c0[i]:c1[i]]
        v = v[np.isfinite(v)]
        if v.size:
            med[i] = v.mean()
            if q:
                pq[i] = np.percentile(v, q)
    # Mismo nombre que la variable de Carlos, con el prefijo "fab_"
    u[f"fab_{nombre}_mean"] = med
    if q:
        u[f"fab_{nombre}_p{q}"] = pq

# Control: qué tanto se parecen las variables de relieve de GLO-30 (Carlos) y de FABDEM (r = correlación)
for a, b in (("slope_deg_mean", "fab_slope_deg_mean"), ("tpi_local_mean", "fab_tpi_local_mean"),
             ("dem_elevation_mean", "fab_dem_elevation_mean")):
    print(f"{a}: GLO-30 media {u[a].mean():.2f} | FABDEM media {u[b].mean():.2f} | r = {u[a].corr(u[b]):.2f}")
# Si la pendiente de GLO-30 se parece a los km de calles, es señal de que mide edificios y no terreno
print("pendiente media vs calles_km: GLO r =", round(u.slope_deg_mean.corr(u.calles_km), 2),
      "| FABDEM r =", round(u.fab_slope_deg_mean.corr(u.calles_km), 2))

# Guarda solo las columnas nuevas; los demás scripts las unen a la malla por cell_id
cols = ["cell_id", "calles_km", "vias_principales_km", "dist_via_principal_m", "dist_centro_m"] + \
       [k for k in u.columns if k.startswith("fab_")]
pd.DataFrame(u[cols]).to_parquet("insumos_celda.parquet")
print("ok", len(u))
