# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Bairon Nicolás Calle Rivera
"""
Fase 7 - Métricas para umbrales ternarios (0.30 / 0.70).

Reusa la misma definición de etiqueta y split cronológico (corte fijo en la columna split del dataset) de 08_clasificador_6h.py,
carga simulate/models/clf_6h.joblib e imprime recall y precisión sobre el split de test
para umbrales 0.20, 0.30 y 0.70, en dos versiones:

- Modelo: la probabilidad cruda del clasificador (sirve de control).
- Sistema: la probabilidad tras la regla de lluvia seca de reglas_alerta.py. Son
  las métricas que publica el dashboard, porque es lo que el semáforo muestra.

Criterio: un umbral se considera activado si proba >= umbral, igual que el semáforo
del dashboard (clasificar_estado) y el gateway simulado.

Control: el modelo en 0.20 debe reproducir ~0.755 / ~0.406 (modelo del 01-oct-2026,
datos reparados el 13-oct-2026).
"""

import argparse
import sys
from pathlib import Path

import joblib
from dataset_6h import DATASET_PATH, FECHA_CORTE_EVALUACION, cargar_datos, preparar_datos
from reglas_alerta import UMBRAL_ALERTA, UMBRAL_PRECAUCION, ajustar_proba
from sklearn.metrics import precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent.parent
SIMULATE_MODELS_DIR = BASE_DIR / "simulate" / "models"

MODEL_PATH = SIMULATE_MODELS_DIR / "clf_6h.joblib"

UMBRALES = [0.20, UMBRAL_PRECAUCION, UMBRAL_ALERTA]


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    print("=== Métricas para umbrales ternarios ===")
    print(f"Fecha de corte de evaluacion: {FECHA_CORTE_EVALUACION}")
    df = cargar_datos()
    feature_cols, p90, train, test, _x_train, _y_train, x_test, y_test = preparar_datos(df)

    print(f"Dataset: {DATASET_PATH}")
    print(f"n train: {len(train)} | n test: {len(test)}")
    print(f"n features: {len(feature_cols)}")
    print(f"p90 (solo train): {p90:.6f}")
    print(f"Positivos en test (label_6h=1): {int(y_test.sum())}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modelo no encontrado: {MODEL_PATH}")

    modelo = joblib.load(MODEL_PATH)
    print(f"Modelo cargado: {MODEL_PATH}")

    proba_modelo = modelo.predict_proba(x_test)[:, 1]
    proba_sistema = ajustar_proba(proba_modelo, x_test["roll_sum_24h"].to_numpy())

    def tabla(titulo, proba):
        print(f"\n=== {titulo} (split test cronológico) ===")
        print(f"{'Umbral':>7}  {'Recall':>10}  {'Precision':>10}")
        print("-" * 32)
        res = {}
        for umbral in UMBRALES:
            y_pred = (proba >= umbral).astype(int)
            rec = recall_score(y_test, y_pred, zero_division=0)
            prec = precision_score(y_test, y_pred, zero_division=0)
            res[umbral] = (rec, prec)
            print(f"{umbral:>7.2f}  {rec:>10.6f}  {prec:>10.6f}")
        return res

    resultados = tabla("Modelo (probabilidad cruda)", proba_modelo)
    tabla("Sistema (con regla de lluvia seca) — lo que publica el dashboard", proba_sistema)
    anulados = int(((proba_modelo >= UMBRAL_PRECAUCION) & (proba_sistema < UMBRAL_PRECAUCION)).sum())
    print(f"\nAvisos del modelo anulados por la regla en test: {anulados}")

    # Control: verificar que el modelo en 0.20 reproduce los valores esperados
    rec_20, prec_20 = resultados[0.20]
    print("\n=== Control (umbral 0.20) ===")
    print(f"Recall obtenido:    {rec_20:.6f}  (esperado ~0.755396)")
    print(f"Precision obtenida: {prec_20:.6f}  (esperado ~0.405928)")

    diff_rec = abs(rec_20 - 0.755396)
    diff_prec = abs(prec_20 - 0.405928)
    if diff_rec > 0.01 or diff_prec > 0.01:
        print("\nADVERTENCIA: Diferencia > 0.01 respecto a la corrida de referencia.")
        print(f"   Delta recall = {diff_rec:.6f}, Delta precision = {diff_prec:.6f}")
        print("   NO editar app.py con estos valores. Revisar consistencia del dataset/modelo.")
        return 1
    else:
        print("\nControl OK: valores reproducen la referencia (diferencia <= 0.01).")
        print("  Seguro para actualizar app.py con las metricas ternarias.")
        return 0


if __name__ == "__main__":
    sys.exit(main())