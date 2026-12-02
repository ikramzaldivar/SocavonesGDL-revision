"""Búsqueda reproducible en OpenAlex (2 de diciembre de 2026). Guarda las consultas y los resultados.

OpenAlex es un catálogo abierto de artículos científicos. Este script hace las mismas búsquedas que se usaron para
revisar la literatura, de modo que cualquiera pueda repetirlas y ver qué apareció y cuántas veces se cita cada trabajo.
Necesita: internet.
Produce: resultados/literatura_openalex.json.
"""
import json
import urllib.parse
import urllib.request

# Nombre corto de cada búsqueda y el texto que se busca
CONSULTAS = {
    "susceptibilidad_ml": "sinkhole susceptibility machine learning",
    "urbano_colapso": "urban ground collapse susceptibility",
    "urbano_sinkhole_rs": "urban sinkhole remote sensing",
    "drenaje_colapso": "road collapse sewer pipe machine learning",
    "insar_sinkhole_precursor": "sinkhole InSAR precursory deformation",
    "guadalajara": "Guadalajara sinkhole",
    "guadalajara_hundimiento": "Guadalajara hundimiento socavón",
    "guadalajara_subsidencia": "Guadalajara land subsidence InSAR",
    "mexico_subsidencia": "Mexico City land subsidence InSAR Sentinel-1",
    "latam_sinkhole": "sinkhole Latin America remote sensing",
    "igarss_sinkhole": "sinkhole",
}
out = {}
for k, q in CONSULTAS.items():
    # Pide los 15 primeros resultados con solo los campos que interesan
    params = {"search": q, "per-page": "15", "select": "id,doi,title,publication_year,primary_location,cited_by_count"}
    # La última búsqueda se limita a congresos y trae 50, para luego quedarse solo con los de IGARSS
    if k == "igarss_sinkhole":
        params["filter"] = "primary_location.source.type:conference"
        params["per-page"] = "50"
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    r = json.load(urllib.request.urlopen(url, timeout=60))
    filas = []
    for w in r["results"]:
        # En la búsqueda de IGARSS se descarta todo lo que no se publicó en ese congreso
        if k == "igarss_sinkhole" and "Geoscience and Remote Sensing Symposium" not in str((((w.get("primary_location") or {}).get("source")) or {}).get("display_name")):
            continue
        # Nombre de la revista o congreso (puede faltar, por eso los "or {}")
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
        filas.append({"año": w["publication_year"], "titulo": w["title"], "fuente": src, "doi": w["doi"], "citas": w["cited_by_count"]})
    # Se guarda la consulta, el total de resultados, la URL exacta y los artículos encontrados
    out[k] = {"consulta": q, "total": r["meta"]["count"], "url": url, "top": filas}
    print(f"\n## {k}: '{q}' → {r['meta']['count']} resultados")
    for f in filas[:12]:
        print(f"  {f['año']} | {f['citas']:>4} | {str(f['titulo'])[:110]} | {str(f['fuente'])[:40]}")
json.dump(out, open("resultados/literatura_openalex.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
