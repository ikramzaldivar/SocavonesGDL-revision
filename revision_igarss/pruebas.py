"""Puntos 1 a 3 de la revisión: modelos simples, control de sesgo de reporte y FABDEM.

Usa las mismas funciones de src/04_train_predict.py (modelos, bloques de 4 km y prueba 2020–2025 → 2026).
"""
import importlib.util
from pathlib import Path
import json
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO + "/src")
spec = importlib.util.spec_from_file_location("tp", REPO + "/src/04_train_predict.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

g = gpd.read_parquet(REPO + "/data/processed/grid_250m_features.parquet")
u = g[g.is_urban_domain == 1].copy().reset_index(drop=True)
u = u.merge(pd.read_parquet("insumos_celda.parquet"), on="cell_id")
feats = [c for c in g.columns if c not in tp.NON_FEATURE_COLS and c not in tp.EXCLUDED_BIASED_COLS]
assert len(feats) == 32
CALLES = ["calles_km", "vias_principales_km", "dist_via_principal_m"]
FAB = {"dem_elevation_mean": "fab_dem_elevation_mean", "slope_deg_mean": "fab_slope_deg_mean",
       "slope_deg_p90": "fab_slope_deg_p90", "tpi_local_mean": "fab_tpi_local_mean", "tpi_local_p10": "fab_tpi_local_p10"}

y_all = u.has_sinkhole.to_numpy(int)
y_pre = u.has_sinkhole_2020_2025.to_numpy(int)
y26 = u.has_sinkhole_2026.to_numpy(int)
nuevas = y_pre == 0
cx, cy = u.geometry.centroid.x.to_numpy(), u.geometry.centroid.y.to_numpy()
FOLDS = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
             .split(np.zeros(len(u)), y_all, u.spatial_block_id.to_numpy()))
salida = {}


def kde(peso_puntos, banda):
    """Densidad gaussiana de celdas con socavón, evaluada en el centro de cada celda."""
    px, py = cx[peso_puntos > 0], cy[peso_puntos > 0]
    w = peso_puntos[peso_puntos > 0]
    out = np.zeros(len(u))
    for i in range(0, len(u), 2000):
        d2 = (cx[i:i + 2000, None] - px[None]) ** 2 + (cy[i:i + 2000, None] - py[None]) ** 2
        out[i:i + 2000] = (np.exp(-d2 / (2 * banda ** 2)) * w).sum(1)
    return out


def metricas(y, s):
    return {"auc": roc_auc_score(y, s), "top10": tp.capture_at_k(y, s, 0.10), "top20": tp.capture_at_k(y, s, 0.20)}


def temporal(s):
    m = metricas(y26, s)
    m["top20_nuevas"] = tp.capture_at_k(y26[nuevas], s[nuevas], 0.20)
    return m


def espacial_de_puntaje(fn):
    """Puntaje que depende de las celdas de entrenamiento (KDE); se arma fuera de pliegue como en la fase 4."""
    oof = np.zeros(len(u))
    for tr, va in FOLDS:
        peso = np.zeros(len(u))
        peso[tr] = y_all[tr]
        oof[va] = fn(peso)[va]
    return metricas(y_all, oof)


def rf(cols, X_df=None):
    X_df = u if X_df is None else X_df
    m = tp.build_models()["RandomForest_Reg"]
    X = X_df[cols].to_numpy("float32")
    oof = np.zeros(len(u))
    for tr, va in FOLDS:
        m.fit(X[tr], y_all[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    esp = metricas(y_all, oof)
    pre = [c for c in cols if "2026" not in c]
    Xp = X_df[pre].to_numpy("float32")
    m.fit(Xp, y_pre)
    p = m.predict_proba(Xp)[:, 1]
    return esp, temporal(p), p


def tabla(nombre, esp, tem):
    salida[nombre] = {"espacial": esp, "temporal": tem}
    print(f"{nombre:<46s} esp AUC {esp['auc']:.3f} top20 {100*esp['top20']:5.1f}% | "
          f"2026 AUC {tem['auc']:.3f} top10 {100*tem['top10']:5.1f}% top20 {100*tem['top20']:5.1f}% "
          f"nuevas {100*tem.get('top20_nuevas', np.nan):5.1f}%")


# ---------- Punto 1: modelos simples contra el modelo ----------
print("\n== Punto 1: modelos simples ==")
esp_rf, tem_rf, p_rf = rf(feats)
tabla("Random Forest, 32 variables (Carlos)", esp_rf, tem_rf)
for nombre, s in (("Cercanía al centro (Catedral)", -u.dist_centro_m.to_numpy()),
                  ("Km de calles en la celda", u.calles_km.to_numpy()),
                  ("Km de vías principales", u.vias_principales_km.to_numpy()),
                  ("Cercanía a vía principal", -u.dist_via_principal_m.to_numpy()),
                  ("Densidad de población", u.densidad_pob_2020_mean.fillna(0).to_numpy())):
    tabla(nombre, metricas(y_all, s), temporal(s))
for banda in (500, 1000, 2000):
    tabla(f"Densidad de socavones previos (KDE {banda} m)",
          espacial_de_puntaje(lambda peso, b=banda: kde(peso, b)),
          temporal(kde(y_pre.astype(float), banda)))
esp_s, tem_s, p_simple = rf(["dist_centro_m"] + CALLES + ["densidad_pob_2020_mean"])
tabla("RF solo con centro + calles + población", esp_s, tem_s)

# Diferencia de AUC 2026 con bootstrap por bloques de 4 km
rng = np.random.default_rng(42)
bloques = u.spatial_block_id.to_numpy()
ub = np.unique(bloques)
idx_b = {b: np.flatnonzero(bloques == b) for b in ub}
kde_pre = kde(y_pre.astype(float), 1000)


def boot_diff(a, b, n=2000):
    d = []
    for _ in range(n):
        idx = np.concatenate([idx_b[k] for k in rng.choice(ub, len(ub))])
        if y26[idx].sum() == 0:
            continue
        d.append(roc_auc_score(y26[idx], a[idx]) - roc_auc_score(y26[idx], b[idx]))
    return np.mean(d), np.percentile(d, [2.5, 97.5])


for nombre, b in (("centro", -u.dist_centro_m.to_numpy()), ("RF simple", p_simple), ("KDE 1 km", kde_pre)):
    m, ic = boot_diff(p_rf, b)
    salida[f"dif_auc_2026_vs_{nombre}"] = [m, *ic]
    print(f"  AUC 2026 RF completo − {nombre}: {m:+.3f} (IC 95 % {ic[0]:+.3f} a {ic[1]:+.3f})")

# ---------- Peso por factor con TreeSHAP sobre LightGBM, igual que la fase 4 ----------
def pilar(c):
    if c in CALLES:
        return "Calles (control de sesgo)"
    return tp.feature_pillar(c.replace("fab_", ""))


def shap_pilares(cols, X_df=None):
    X_df = u if X_df is None else X_df
    m = tp.build_models()["LightGBM_Reg"]
    X = X_df[cols].to_numpy("float32")
    m.fit(X, y_all)
    contrib = m.named_steps["clf"].predict(m.named_steps["imp"].transform(X), pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(0), index=cols)
    pct = (100 * imp.groupby(pilar).sum() / imp.sum()).round(1).sort_values(ascending=False)
    rank = imp.sort_values(ascending=False).index.tolist()
    return pct, rank


print("\n== Peso por factor ==")
pct, rank = shap_pilares(feats)
print("Original (debe dar 62.8 / 30.6 / 6.6):", pct.to_dict())
print("  top 9:", rank[:9])
salida["shap_original"] = pct.to_dict()

# ---------- Punto 2: control por sesgo de reporte ----------
print("\n== Punto 2: + calles como control ==")
esp_c, tem_c, _ = rf(feats + CALLES)
tabla("RF 32 variables + 3 de calles", esp_c, tem_c)
pct, rank = shap_pilares(feats + CALLES)
print("Pilares:", pct.to_dict())
print("  top 9:", rank[:9])
salida["shap_con_calles"] = pct.to_dict()
salida["top9_con_calles"] = rank[:9]

# ---------- Punto 3: FABDEM en lugar de GLO-30 ----------
print("\n== Punto 3: FABDEM ==")
fab_cols = [FAB.get(c, c) for c in feats]
esp_f, tem_f, _ = rf(fab_cols)
tabla("RF 32 variables con FABDEM", esp_f, tem_f)
pct, rank = shap_pilares(fab_cols)
print("Pilares:", pct.to_dict())
print("  posiciones relieve:", {c: rank.index(c) + 1 for c in FAB.values()})
salida["shap_fabdem"] = pct.to_dict()
pct, rank = shap_pilares(fab_cols + CALLES)
print("FABDEM + calles, pilares:", pct.to_dict())
print("  top 9:", rank[:9])
salida["shap_fabdem_calles"] = pct.to_dict()
salida["top9_fabdem_calles"] = rank[:9]
esp_fc, tem_fc, _ = rf(fab_cols + CALLES)
tabla("RF FABDEM + calles", esp_fc, tem_fc)

json.dump(salida, open("resultados_revisor.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
