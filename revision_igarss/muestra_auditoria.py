"""Muestra al azar de 30 socavones para auditar a mano contra su nota original."""
from pathlib import Path

import geopandas as gpd
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ORIG = REPO.parent / "SocavonesGDL" / "data" / "raw"
s = gpd.read_parquet(REPO / "data/processed/sinkholes_clean.parquet")
inf = pd.read_csv(ORIG / "socavones_zmg_informador_2020_2026.csv")
dep = pd.read_csv(ORIG / "socavones_ZMG_depurado.csv")
m = s.sample(30, random_state=42).sort_values("fecha").reset_index(drop=True)


dep["f"] = pd.to_datetime(dep.fecha, errors="coerce")
inf["f"] = pd.to_datetime(inf.fecha, errors="coerce")


def notas(r):
    """Nota candidata: misma colonia (o mismo municipio) y fecha a 15 días o menos; la diferencia de días se anota."""
    if r.source == "citizen_report":
        return "Reporte de la plataforma ciudadana (sin nota)"
    out = []
    for tabla, col_url in ((dep, "url_principal"), (inf, "url_fuente")):
        dias = (tabla.f - r.fecha).dt.days.abs()
        mismo = tabla.colonia.fillna("").str.lower().str.strip() == str(r.colonia or "").lower().strip()
        c = tabla[(dias <= 15) & (mismo | (tabla.municipio == r.municipio))].assign(d=dias).sort_values(["d"])
        for x in c.head(2).itertuples():
            if isinstance(getattr(x, col_url), str):
                out.append(f"{getattr(x, col_url)}  (nota del {str(x.f.date())}, {int(x.d)} días de diferencia)")
    out = list(dict.fromkeys(out))
    return "\n".join(out[:3]) if out else "Buscar por fecha y colonia"


t = pd.DataFrame({
    "n": range(1, 31), "id_base": m.source + ":" + m.source_id.astype(str), "fecha": m.fecha.dt.date, "municipio": m.municipio,
    "colonia": m.colonia, "calle": m.calle, "cruces": m.cruces, "causa_registrada": m.causa_normalizada, "tamaño": m.tamano,
    "lat": m.lat.round(6), "lon": m.lon.round(6),
    "ver_en_mapa": "https://www.google.com/maps?q=" + m.lat.round(6).astype(str) + "," + m.lon.round(6).astype(str),
    "nota_original": [notas(r) for r in m.itertuples()],
    "¿Es un socavón y no un bache? (sí/no/dudoso)": "", "¿La ubicación cae a menos de 250 m de lo que dice la nota? (sí/no)": "",
    "¿Está duplicado con otro registro? (no / id)": "", "¿La causa registrada coincide con la nota? (sí/no)": "", "Comentarios": "",
})
salida = Path(__file__).resolve().parent / "resultados" / "auditoria_30_socavones.xlsx"
with pd.ExcelWriter(salida, engine="openpyxl") as w:
    t.to_excel(w, index=False, sheet_name="auditoria")
    ws = w.sheets["auditoria"]
    for col, ancho in zip("ABCDEFGHIJKLMNOPQR", (4, 18, 11, 14, 18, 26, 18, 18, 12, 10, 11, 30, 50, 18, 20, 18, 18, 30)):
        ws.column_dimensions[col].width = ancho
print(t.id_base.str.split(":").str[0].value_counts().to_dict(), "| sin nota encontrada:",
      int((t.nota_original == "Buscar por fecha y colonia").sum()), "|", salida)
