"""Figura del resumen de IGARSS 2027: la misma Figura 2 del artículo, pero legible en una impresora en blanco y negro.

Los tres factores tienen tonos de gris muy distintos (oscuro, claro y medio con rayas), y el texto de cada barra
va en blanco o negro según el fondo.
Necesita: resultados/igarss_numeros.json (de igarss_numeros.py).
Produce: resultados/igarss_fig_resumen.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "resultados"
N = json.load(open(OUT / "igarss_numeros.json", encoding="utf-8"))
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.linewidth": 0.6, "hatch.linewidth": 0.6})

# (nombre en el JSON, etiqueta, color, rayado, color del número)
FAC = [("Uso de suelo y densificación", "Land use", "#9E2A14", "", "white"),
       ("Inundaciones y topografía", "Flood & terrain", "#B9D3EC", "", "black"),
       ("Presión sobre el drenaje", "Drainage", "#2A8C80", "////", "white")]

fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.35), dpi=300, gridspec_kw={"width_ratios": [1, 1.25]})
# (a) % de |SHAP| por factor, con todos los años y sin imágenes de 2026
for j, clave in enumerate(("shap_todos", "shap_pre2026")):
    base = 0
    for f, nombre, color, rayas, letra in FAC:
        val = N["factores"][clave]["pct"][f]
        ax[0].bar(j, val, bottom=base, color=color, hatch=rayas, width=0.6, edgecolor="black", lw=0.4,
                  label=nombre if j == 0 else None)
        ax[0].text(j, base + val / 2, f"{val:.0f}", ha="center", va="center", fontsize=7, color=letra, fontweight="bold",
                   bbox=dict(fc=color, ec="none", pad=0.5) if rayas else None)
        base += val
ax[0].set_xticks([0, 1], ["All\nyears", "2020–25\nonly"], fontsize=7)
ax[0].set_xlim(-0.55, 1.55)
ax[0].set_ylabel("Share of mean |SHAP| (%)")
ax[0].set_ylim(0, 100)
ax[0].legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=0.9,
             columnspacing=0.5, handletextpad=0.3)
ax[0].text(-0.42, -0.2, "(a)", transform=ax[0].transAxes, fontsize=8, fontweight="bold")
# (b) captura en el 20 % dentro de cada anillo: modelo (oscuro) contra cercanía al centro (claro con rayas)
an = N["anillos"]["por_anillo"]
xs = np.arange(len(an))
ax[1].bar(xs - 0.2, [100 * d["RF_top20"] for d in an.values()], 0.4, color="#9E2A14", edgecolor="black", lw=0.4, label="RF")
ax[1].bar(xs + 0.2, [100 * d["centro_top20"] for d in an.values()], 0.4, color="#D9D4CC", hatch="\\\\\\\\",
          edgecolor="black", lw=0.4, label="Distance")
ax[1].axhline(20, ls="--", lw=0.7, color="#333", label="Random")
ax[1].set_xticks(xs, [f"{k.replace('-', '–')}\n({d['n26']})" for k, d in an.items()], fontsize=7)
ax[1].set_xlabel("Ring (km) and 2026 cells", fontsize=7)
ax[1].set_ylabel("2026 cells in top 20% (%)")
ax[1].set_ylim(0, 100)
ax[1].legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=0.9,
             columnspacing=0.6, handletextpad=0.3)
ax[1].text(-0.36, -0.2, "(b)", transform=ax[1].transAxes, fontsize=8, fontweight="bold")
fig.tight_layout(w_pad=0.6)
fig.savefig(OUT / "igarss_fig_resumen.png", dpi=300)
print("ok", OUT / "igarss_fig_resumen.png")
