"""Figura: socavones de 2026 encontrados en el 20 % de mayor riesgo dentro de cada anillo de distancia al centro.

Barras rojas = modelo, barras grises = cercanía al centro, línea punteada = lo que daría el azar (20 %).
Si la barra roja pasa la línea, el modelo encuentra socavones dentro del anillo mejor que eligiendo celdas al azar.
Necesita: resultados/anillos.json (de anillos.py).
Produce: fig_anillos_es.png y fig_anillos_en.png en Entrega_final/resultados.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Captura (%) del modelo y de la línea base en cada anillo, y cuántas celdas con socavón de 2026 tiene cada uno
r = json.load(open("resultados/anillos.json", encoding="utf-8"))["anillos"]
anillos = list(r)
modelo = [100 * r[a]["RF completo (32)"]["top20_26"] for a in anillos]
centro = [100 * r[a]["Cercanía al centro"]["top20_26"] for a in anillos]
n = [r[a]["pos26"] for a in anillos]
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})
OUT = Path(__file__).resolve().parents[2] / "Entrega_final" / "resultados"
# Textos en los dos idiomas: eje y, leyendas y la palabra "celdas"
TXT = {"es": ("Socavones de 2026 encontrados (%)", "Modelo", "Cercanía al centro", "Azar (20 %)", "celdas"),
       "en": ("2026 sinkholes captured (%)", "Model", "Distance to centre", "Random (20%)", "cells")}
for lang, (ylab, lm, lc, la, cel) in TXT.items():
    fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=300)
    # Dos barras por anillo, una a cada lado de la posición x
    x = np.arange(len(anillos))
    ax.bar(x - 0.19, modelo, 0.38, color="#B5361C", label=lm)
    ax.bar(x + 0.19, centro, 0.38, color="#9AA5B1", label=lc)
    ax.axhline(20, color="#1E1C22", lw=0.8, ls="--", label=la)
    # Valor del modelo arriba de cada barra roja
    for i, v in enumerate(modelo):
        ax.text(i - 0.19, v + 2, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_xticks(x, [f"{a}\n(n = {k} {cel})" for a, k in zip(anillos, n)], fontsize=7)
    ax.set_ylabel(ylab)
    ax.set_ylim(0, 112)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_anillos_{lang}.png", dpi=300)
print("ok")
