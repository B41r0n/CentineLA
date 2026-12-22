# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Bairon Nicolás Calle Rivera
"""
Fase 2, paso 3 - Proxy SCS-CN para La Honda.

Lee los historico_*.csv de data/raw, inspecciona la serie cruda para decidir
la agregacion, limpia por estacion, arma P_basin y calcula el proxy Q_scs.

Si el proxy ya existe, se fusiona con él: data/raw puede tener solo los últimos días,
y las horas que los crudos no cubren (o cubren con menos estaciones) se conservan.
Para reconstruirlo desde cero, borrar antes el CSV de salida.

Uso:
    python 04_scs_cn_proxy.py

Salida:
    ../data/processed/proxy_q_la_honda.csv
"""

import argparse
import os
from pathlib import Path

import pandas as pd
from cuenca_la_honda_params import CN, IA_MM, S_MM, q_scs

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"

STATION_META = {
    "historico_0027015290.csv": {
        "codigo": "0027015290",
        "nombre": "Pajarito",
        "sensor_principal": 240,
    },
    "historico_0027015310.csv": {
        "codigo": "0027015310",
        "nombre": "Metromedellin",
        "sensor_principal": 240,
    },
    "historico_0027015330.csv": {
        "codigo": "0027015330",
        "nombre": "Olaya Herrera",
        "sensor_principal": 240,
        "sensor_qa": 257,
    },
}
HISTORICO_FILES = [DATA_RAW_DIR / nombre for nombre in STATION_META]

SENSOR_CANDIDATES = ["codigosensor", "sensor", "id_sensor", "idsensor"]
PRECIP_CANDIDATES = ["valorobservado", "precipitacion", "precip", "lluvia"]
TIME_CANDIDATES = ["fechaobservacion", "fecha_observacion", "timestamp", "datetime", "time"]


def detectar_columna(df, candidatos):
    for nombre in df.columns:
        nombre_norm = str(nombre).strip().lower()
        if nombre_norm in candidatos:
            return nombre
    return None


def inspeccionar_csv(path):
    df = pd.read_csv(path)
    print(f"\n=== {path.name} ===")
    print(f"shape: {df.shape}")
    print("dtypes:")
    print(df.dtypes)
    print("sample 10:")
    print(df.head(10).to_string(index=False))

    sensor_col = detectar_columna(df, SENSOR_CANDIDATES)
    value_col = detectar_columna(df, PRECIP_CANDIDATES)
    time_col = detectar_columna(df, TIME_CANDIDATES)

    print(f"sensor_col: {sensor_col}")
    if sensor_col is not None:
        sensores = sorted(pd.Series(df[sensor_col].dropna().unique()).astype(str).tolist())
        print(f"unique sensors: {sensores}")

    print(f"precip_col: {value_col}")
    if value_col is not None:
        valores = pd.to_numeric(df[value_col], errors="coerce")
        print(
            "precip numeric range:",
            float(valores.min()),
            float(valores.max()),
        )

    print(f"time_col: {time_col}")
    if time_col is not None:
        ts = pd.to_datetime(df[time_col], format="ISO8601", errors="coerce")
        diffs = ts.sort_values().diff().dropna()
        print("median diff:", diffs.median())
        print("top diffs:")
        print(diffs.value_counts().head(10).to_string())
        print("ts range:", ts.min(), ts.max())

    print(
        "conclusion: series de lluvia con muestreo tipicamente cada 10 minutos; "
        "se tratan como incrementos por basculada, por lo que el resample a 1h usa sum()"
    )
    return df


def cargar_estacion(path):
    meta = STATION_META[path.name]
    df = pd.read_csv(path)

    sensor_col = detectar_columna(df, SENSOR_CANDIDATES)
    value_col = detectar_columna(df, PRECIP_CANDIDATES)
    time_col = detectar_columna(df, TIME_CANDIDATES)

    if sensor_col is None or value_col is None or time_col is None:
        raise ValueError(f"No pude detectar columnas clave en {path.name}")

    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], format="ISO8601", errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[time_col])

    if meta.get("sensor_qa") is not None:
        n_qa = int((df[sensor_col] == meta["sensor_qa"]).sum())
        print(
            f"{meta['nombre']}: se aislan {n_qa} filas del sensor QA {meta['sensor_qa']} "
            "para no usarlas en el proxy"
        )
    df = df[df[sensor_col] == meta["sensor_principal"]].copy()
    print(f"{meta['nombre']}: usando solo sensor {meta['sensor_principal']} ({len(df)} filas)")

    df = df.drop_duplicates()
    serie = (
        df[[time_col, value_col]]
        .rename(columns={time_col: "timestamp", value_col: "precip_mm"})
        .sort_values("timestamp")
        .set_index("timestamp")["precip_mm"]
    )
    serie = serie.groupby(level=0).sum(min_count=1)

    if serie.empty:
        raise ValueError(f"La serie limpia de {path.name} quedo vacia")

    hourly = serie.resample("1h").sum(min_count=1)
    hourly.name = meta["nombre"]
    return hourly


def calcular_p_basin(series_map):
    df = pd.concat(series_map.values(), axis=1, join="outer")
    df = df.asfreq("1h")
    df.index.name = "timestamp"

    p_basin = df.mean(axis=1, skipna=True)
    n_estaciones = df.notna().sum(axis=1)
    return df, p_basin, n_estaciones


def fusionar_con_historico(p_basin, n_estaciones, path):
    """Une la lluvia recién calculada con la del proxy guardado, hora por hora.

    Gana la fila nueva si tiene al menos tantas estaciones como la guardada: así una
    estación atrasada recupera sus horas y no se pierde lo que los crudos no traen.
    """
    if not path.exists():
        return p_basin, n_estaciones

    nuevo = pd.DataFrame({"P_basin": p_basin, "n_estaciones_disponibles": n_estaciones})
    previo = pd.read_csv(
        path, usecols=["timestamp", *nuevo.columns], parse_dates=["timestamp"], index_col="timestamp",
        float_precision="round_trip",  # sin esto, cada corrida altera el último decimal del histórico
    )
    n_previo = previo["n_estaciones_disponibles"].reindex(nuevo.index).fillna(0)
    nuevo = nuevo[nuevo["n_estaciones_disponibles"] >= n_previo]

    unido = pd.concat([previo[~previo.index.isin(nuevo.index)], nuevo]).sort_index().asfreq("1h")
    print(f"Fusion con el proxy existente: {len(previo)} filas guardadas -> {len(unido)}")
    return unido["P_basin"], unido["n_estaciones_disponibles"].fillna(0).astype(int)


def calcular_proxy_scs_cn(p_basin):
    p_acc_24h = p_basin.rolling(window=24, min_periods=1).sum()
    validos = p_basin.notna().rolling(window=24, min_periods=1).sum()
    p_acc_24h = p_acc_24h.mask(validos < 12)

    return p_acc_24h, q_scs(p_acc_24h)


def verificar_salida(path_out):
    df = pd.read_csv(path_out, parse_dates=["timestamp"])
    print("\n=== Verificacion obligatoria ===")
    print(f"len(df): {len(df)}")
    print(f"rango fechas: {df['timestamp'].min()} -> {df['timestamp'].max()}")

    q = df["Q_scs_proxy"]
    print(f"% filas con Q_scs_proxy NaN: {q.isna().mean() * 100:.2f}%")
    print(f"% filas con Q_scs_proxy == 0: {(q == 0).mean() * 100:.2f}%")

    q_no_nan = q.dropna()
    print(f"Q_scs_proxy min: {q_no_nan.min():.6f}")
    print(f"Q_scs_proxy max: {q_no_nan.max():.6f}")
    print(f"Q_scs_proxy mean: {q_no_nan.mean():.6f}")

    # Hueco real confirmado contra el CSV crudo (ver METROMEDELLIN_GAP_* en 06_etl_features.py)
    ventana = df[(df["timestamp"] >= "2019-02-18 16:00:00") & (df["timestamp"] <= "2019-07-26 11:00:00")]
    print("\nChequeo del hueco de Metromedellin (2019-02-18 16:00 -> 2019-07-26 11:00):")
    print(f"filas en ventana: {len(ventana)}")
    print("n_estaciones_disponibles value_counts:")
    print(ventana["n_estaciones_disponibles"].value_counts(dropna=False).sort_index().to_string())
    print(f"min n_estaciones_disponibles en ventana: {ventana['n_estaciones_disponibles'].min()}")
    print(f"max n_estaciones_disponibles en ventana: {ventana['n_estaciones_disponibles'].max()}")
    print(f"filas con n_estaciones_disponibles == 2: {(ventana['n_estaciones_disponibles'] == 2).sum()}")
    print(f"filas con P_basin == 0 en ventana: {(ventana['P_basin'] == 0).sum()}")
    print(f"filas con P_basin NaN en ventana: {ventana['P_basin'].isna().sum()}")


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    print("=== PASO 0 - Inspeccion ===")
    archivos_existentes = [p for p in HISTORICO_FILES if p.exists()]
    archivos_faltantes = [p for p in HISTORICO_FILES if not p.exists()]
    for p in archivos_faltantes:
        print(f"AVISO: no existe {p.name} - se omite esta estacion (ej. Pajarito suspendida).")
    if not archivos_existentes:
        raise FileNotFoundError(
            "No hay ningun archivo historico en data/raw/ - revisa la conexion con IDEAM."
        )
    for path in archivos_existentes:
        inspeccionar_csv(path)

    print("\n=== PASO 1 - Limpieza por estacion ===")
    hourly_series = {}
    for path in archivos_existentes:
        meta = STATION_META[path.name]
        hourly_series[meta["nombre"]] = cargar_estacion(path)

    print("\n=== PASO 2 - P_basin ===")
    merged_hourly, p_basin, n_estaciones = calcular_p_basin(hourly_series)
    print(f"timestamp coverage: {merged_hourly.index.min()} -> {merged_hourly.index.max()}")
    print(f"filas horarias en union: {len(merged_hourly)}")
    out_path = DATA_PROCESSED_DIR / "proxy_q_la_honda.csv"
    p_basin, n_estaciones = fusionar_con_historico(p_basin, n_estaciones, out_path)
    print(f"P_basin NaN: {p_basin.isna().sum()}")

    print("\n=== PASO 3 - SCS-CN ===")
    p_acc_24h, q = calcular_proxy_scs_cn(p_basin)
    print(f"CN importado desde cuenca_la_honda_params.py: {CN}")
    print(f"S = {S_MM:.6f}")
    print(f"Ia = {IA_MM:.6f}")

    print("\n=== PASO 4 - Guardar ===")
    salida = pd.DataFrame(
        {
            "timestamp": p_basin.index,
            "P_basin": p_basin.values,
            "P_acc_24h": p_acc_24h.values,
            "Q_scs_proxy": q.values,
            "n_estaciones_disponibles": n_estaciones.values,
        }
    )
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    # Reemplazo atómico: si el proceso muere al escribir, el histórico queda intacto.
    tmp_path = out_path.with_suffix(".tmp")
    salida.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    print(f"Guardado: {out_path}")

    verificar_salida(out_path)


if __name__ == "__main__":
    main()