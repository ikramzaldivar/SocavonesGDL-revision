"""Fase 2 con la calibración corregida, sin modificar src/02.

Diagnóstico (2 de diciembre de 2026): en el catálogo Earth Search, los DN de todas las escenas (2020, 2025 y 2026)
ya vienen sin el +1000 de la línea base 04.00 (el rojo tiene p5 de 230–400), aunque el STAC declara offset −0.1.
La regla de src/02 (aplicar −0.1 si el p5 de la banda ≥ 950) se decide por banda: en NIR y SWIR16, que son
brillantes, casi siempre se aplica y en rojo y verde no, lo que sesga NDVI, NDBI y MNDWI. Además, en 2020 entran
escenas duplicadas (misma fecha con versión _0 y _1). Aquí se usa offset 0 en todas las bandas y una escena por fecha.

En palabras sencillas: el satélite guarda cada píxel como un número entero (DN) que se convierte en reflectancia
con reflectancia = DN × 0.0001 + offset. A algunas bandas se les restaba 0.1 de más y a otras no, y eso movía los
índices. Este script reutiliza el código de la fase 2 de Carlos, pero reemplaza dos funciones antes de correrlo.
Uso: python fase2_corregida.py --fechas 2020-06-01/2020-10-31 --nombre 2020 (y lo mismo para 2025 y 2026).
Produce: s2_corregido/ndvi_<nombre>.tif, ndbi_<nombre>.tif, mndwi_<nombre>.tif y escenas_<nombre>.json.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pystac_client

# Carga src/02_build_satellite_stack.py como módulo "f2" para usar sus funciones sin modificar el archivo
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
spec = importlib.util.spec_from_file_location("f2", REPO / "src" / "02_build_satellite_stack.py")
f2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f2)

# Corrección 1: escala 0.0001 y offset 0 en todas las bandas
f2.get_scale_offset = lambda item, asset: (0.0001, 0.0)  # los DN ya vienen sin el +1000
_original = f2.select_sentinel_items


def sin_duplicados(catalog, bbox, date_range, max_cloud, max_per_tile):
    """Igual que src/02, pero con una sola escena por fecha y mosaico (se queda con la versión más reciente)."""
    # Corrección 2. Pide más escenas de las necesarias y luego filtra
    items, tiles = _original(catalog, bbox, date_range, max_cloud, max_per_tile * 3)
    elegidas, vistas = [], set()
    # Orden: menos nubes primero y, a igual nubosidad, la versión más nueva (_1 antes que _0)
    for it in sorted(items, key=lambda i: (i.properties.get("eo:cloud_cover", 100), -int(i.id.split("_")[3]))):
        # clave = mosaico + fecha; si ya se tomó una escena con esa clave, la otra es un duplicado
        clave = "_".join(it.id.split("_")[1:3])
        cuenta = sum(1 for x in elegidas if x.id.split("_")[1] == it.id.split("_")[1])
        if clave in vistas or cuenta >= max_per_tile:
            continue
        vistas.add(clave)
        elegidas.append(it)
    print(f"  [{date_range}] sin duplicados: {[i.id for i in elegidas]}")
    return elegidas, tiles


# A partir de aquí, cuando el código de la fase 2 busca escenas, usa la versión sin duplicados
f2.select_sentinel_items = sin_duplicados

# Lee de la línea de comandos el rango de fechas y el nombre que llevarán los archivos
p = argparse.ArgumentParser()
p.add_argument("--fechas", required=True)
p.add_argument("--nombre", required=True)
a = p.parse_args()
out = Path(__file__).resolve().parent / "s2_corregido"
out.mkdir(exist_ok=True)
# Misma cuadrícula de 20 m que la fase 2; máximo 20 % de nubes y hasta 4 escenas por mosaico
alto, ancho, tr = f2.build_target_grid(f2.DEFAULT_BBOX_WGS84, f2.TARGET_CRS, f2.DEFAULT_RESOLUTION_M)
cat = pystac_client.Client.open(f2.STAC_URL)
items, _ = f2.select_sentinel_items(cat, f2.DEFAULT_BBOX_WGS84, a.fechas, 20.0, 4)
# Compuesto de mediana de las cuatro bandas y los tres índices: (banda A − banda B) / (banda A + banda B)
c = f2.build_sentinel_composite_low_ram(items, ["red", "green", "nir", "swir16"], alto, ancho, tr, f2.TARGET_CRS)
capas = {f"ndvi_{a.nombre}": f2.safe_index(c["nir"] - c["red"], c["nir"] + c["red"]),
         f"ndbi_{a.nombre}": f2.safe_index(c["swir16"] - c["nir"], c["swir16"] + c["nir"]),
         f"mndwi_{a.nombre}": f2.safe_index(c["green"] - c["swir16"], c["green"] + c["swir16"])}
for k, v in capas.items():
    f2.write_geotiff(v, out / f"{k}.tif", tr, f2.TARGET_CRS, k)
    print(f"  {k}: media {np.nanmean(v):.3f}")
# Se guarda qué escenas se usaron, para poder repetirlo
json.dump({"fechas": a.fechas, "escenas": [i.id for i in items]}, open(out / f"escenas_{a.nombre}.json", "w"), indent=1)
