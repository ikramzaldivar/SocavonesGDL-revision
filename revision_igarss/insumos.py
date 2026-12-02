"""Construye por celda: calles de OSM, distancia al centro y relieve con FABDEM (terreno sin edificios)."""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from shapely.geometry import LineString, Point

REPO = str(Path(__file__).resolve().parents[1])
g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True)
print("crs malla", u.crs)

# ---------- Calles de OSM ----------
PRINCIPALES = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link", "secondary_link"}
els = json.load(open("osm_calles.json", encoding="utf-8"))["elements"]
filas = [(e["tags"]["highway"] in PRINCIPALES, LineString([(p["lon"], p["lat"]) for p in e["geometry"]]))
         for e in els if e["type"] == "way" and len(e.get("geometry", [])) > 1]
calles = gpd.GeoDataFrame({"principal": [f[0] for f in filas]}, geometry=[f[1] for f in filas], crs=4326).to_crs(u.crs)
print("tramos OSM", len(calles), "principales", int(calles.principal.sum()))

pedazos = gpd.overlay(calles, u[["cell_id", "geometry"]], how="intersection", keep_geom_type=True)
pedazos["km"] = pedazos.length / 1000
largo = pedazos.groupby("cell_id").km.sum()
largo_p = pedazos[pedazos.principal].groupby("cell_id").km.sum()
u["calles_km"] = u.cell_id.map(largo).fillna(0.0)
u["vias_principales_km"] = u.cell_id.map(largo_p).fillna(0.0)
centros = u.geometry.centroid
u["dist_via_principal_m"] = centros.distance(calles[calles.principal].union_all())

# Catedral de Guadalajara como centro de la ciudad
centro = gpd.GeoSeries([Point(-103.3475, 20.6767)], crs=4326).to_crs(u.crs).iloc[0]
u["dist_centro_m"] = centros.distance(centro)

# ---------- Relieve con FABDEM sobre la misma malla de 20 m de Carlos ----------
meta = json.load(open(REPO + "/data/processed/rasters/rasters_metadata.json", encoding="utf-8"))
res, _, x0, _, _, y0 = meta["transform"]
alto, ancho = meta["shape"]
dst_tr = rasterio.transform.from_origin(x0, y0, res, res)
dem = np.full((alto, ancho), np.nan, "float32")
with rasterio.open("N20W104_FABDEM.tif") as src:
    reproject(rasterio.band(src, 1), dem, dst_transform=dst_tr, dst_crs=meta["crs"],
              resampling=Resampling.bilinear, dst_nodata=np.nan)

# Mismo cálculo que build_dem_derivatives de la fase 2
gy, gx = np.gradient(dem, res)
pendiente = np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")
win = max(3, int(round(500.0 / res)) | 1)
pad = win // 2
lleno = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
csum = np.pad(np.pad(lleno, pad, mode="edge"), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
media = (csum[win:, win:] - csum[:-win, win:] - csum[win:, :-win] + csum[:-win, :-win]) / float(win * win)
tpi = np.where(np.isfinite(dem), dem - media, np.nan).astype("float32")

# Mismo resumen por celda que la fase 3
c = 250.0
r0 = np.floor(u.grid_row.values * c / res).astype(int)
r1 = np.minimum(alto, np.ceil((u.grid_row.values + 1) * c / res).astype(int))
c0 = np.floor(u.grid_col.values * c / res).astype(int)
c1 = np.minimum(ancho, np.ceil((u.grid_col.values + 1) * c / res).astype(int))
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
    u[f"fab_{nombre}_mean"] = med
    if q:
        u[f"fab_{nombre}_p{q}"] = pq

for a, b in (("slope_deg_mean", "fab_slope_deg_mean"), ("tpi_local_mean", "fab_tpi_local_mean"),
             ("dem_elevation_mean", "fab_dem_elevation_mean")):
    print(f"{a}: GLO-30 media {u[a].mean():.2f} | FABDEM media {u[b].mean():.2f} | r = {u[a].corr(u[b]):.2f}")
print("pendiente media vs calles_km: GLO r =", round(u.slope_deg_mean.corr(u.calles_km), 2),
      "| FABDEM r =", round(u.fab_slope_deg_mean.corr(u.calles_km), 2))

cols = ["cell_id", "calles_km", "vias_principales_km", "dist_via_principal_m", "dist_centro_m"] + \
       [k for k in u.columns if k.startswith("fab_")]
pd.DataFrame(u[cols]).to_parquet("insumos_celda.parquet")
print("ok", len(u))
