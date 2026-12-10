"""Prueba de DeLong para comparar dos AUC calculados sobre las mismas celdas (versión rápida con rangos).

La usa igarss_numeros.py. Es la misma función que estaba en fuentes.py (ahora en corrida_anterior/).
"""
import numpy as np
from scipy import stats

# ---------- DeLong rápido (Sun y Xu, 2014) ----------
# La prueba de DeLong dice si el AUC de dos modelos es distinto de verdad o si la diferencia puede ser casualidad,
# cuando los dos se calificaron con las mismas celdas. Devuelve la diferencia de AUC y su valor p.


def _midrank(x):
    # Lugar (rango) de cada valor al ordenarlos de menor a mayor; si hay empates, todos reciben el promedio
    # de los lugares que ocupan
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong(y_true, a, b):
    pos, neg = y_true == 1, y_true == 0
    m, n = pos.sum(), neg.sum()
    v10, v01, aucs = [], [], []
    for s in (a, b):
        # AUC calculado con los rangos, y lo que aporta cada celda con socavón (v10) y sin socavón (v01)
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(s)
        auc = (tz[pos].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((tz[pos] - tx) / n)
        v01.append(1 - (tz[neg] - ty) / m)
    # Varianza de la diferencia de AUC; z mide cuántas "desviaciones" se aleja la diferencia de cero
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    # Valor p de dos colas: si es menor a 0.05, la diferencia se considera significativa
    return aucs[0] - aucs[1], 2 * stats.norm.sf(abs(z))
