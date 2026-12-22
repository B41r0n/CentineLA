# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Bairon Nicolás Calle Rivera
"""
Carga de dataset_6h.csv, ventana de evaluación y etiqueta binaria: única fuente
para el entrenamiento (08) y las métricas publicadas (10).
"""

from pathlib import Path

import pandas as pd

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "dataset_6h.csv"

TARGET_COL = "target_6h"
SPLIT_COL = "split"
TIMESTAMP_COL = "timestamp"

# Fecha de congelación de la ventana de evaluación. Las actualizaciones en vivo
# extienden dataset_6h.csv, pero las métricas reportadas corresponden al test
# hasta esta fecha para garantizar reproducibilidad.
FECHA_CORTE_EVALUACION = "2026-09-30 23:00"


def cargar_datos():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"No existe el archivo esperado: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH, parse_dates=[TIMESTAMP_COL])
    df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)
    corte = pd.Timestamp(FECHA_CORTE_EVALUACION)
    df = df[df[TIMESTAMP_COL] <= corte].reset_index(drop=True)
    return df


def preparar_datos(df):
    feature_cols = [
        col
        for col in df.columns
        if col not in {TIMESTAMP_COL, TARGET_COL, SPLIT_COL}
    ]

    train = df[df[SPLIT_COL] == "train"].copy()
    test = df[df[SPLIT_COL] == "test"].copy()

    if train.empty or test.empty:
        raise ValueError("Split invalido: train o test quedo vacio")

    p90 = float(train[TARGET_COL].quantile(0.90))
    train["label_6h"] = (train[TARGET_COL] > p90).astype(int)
    test["label_6h"] = (test[TARGET_COL] > p90).astype(int)

    x_train = train[feature_cols]
    y_train = train["label_6h"]
    x_test = test[feature_cols]
    y_test = test["label_6h"]

    return feature_cols, p90, train, test, x_train, y_train, x_test, y_test
