# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Bairon Nicolás Calle Rivera
"""
Módulo 11: Actualización en vivo desde IDEAM (Socrata) con BD SQLite local.

Flujo:
1. Para cada estación (Metromedellín y Olaya Herrera; Pajarito está suspendida),
   lee el último timestamp en data/raw/historico_<codigo>.csv. Si el CSV no existe
   (p. ej. en Streamlit Cloud, donde data/raw no se versiona), parte del último
   timestamp del proxy menos 72 h.
2. Consulta Socrata (s54a-sgyg) solo el rango [último_ts, ahora] en hora de Colombia
3. Append al CSV sin duplicar por (fechaobservacion, codigoestacion, codigosensor)
4. Ejecuta pipeline: 04_scs_cn_proxy.py -> 06_etl_features.py -> 09_gateway_simulado.py
   (04 fusiona con el proxy anterior para no perder el histórico)
5. Regenera data/processed/centinela.db (tabla lecturas) desde log_gateway_simulado.csv.
   Es una copia de respaldo para consultas externas: el dashboard lee los CSV.
6. _asegurar_db_sembrada() crea la BD si no existe; la llama el dashboard al iniciar
   (importar este módulo no tiene efectos secundarios)

Si cualquier paso falla (incluida la validación batch vs streaming de 09, que sale
con código != 0), se devuelve ok=False y proxy, dataset y log quedan como estaban.
"""

import argparse
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from sodapy import Socrata

# Cargar 02_pull_historico via importlib (nombre con número no es identificador válido)
_PULL_HIST_PATH = Path(__file__).resolve().parent.parent / "scripts" / "02_pull_historico.py"
_pull_spec = importlib.util.spec_from_file_location("pull_historico", _PULL_HIST_PATH)
_pull_mod = importlib.util.module_from_spec(_pull_spec)
_pull_spec.loader.exec_module(_pull_mod)

DATASET_HISTORICO = _pull_mod.DATASET_HISTORICO
candidatos_codigo = _pull_mod.candidatos_codigo
detecta_campo_codigo = _pull_mod.detecta_campo_codigo
inspecciona = _pull_mod.inspecciona

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
DB_PATH = DATA_PROCESSED_DIR / "centinela.db"

ESTACIONES_ACTIVAS = {"0027015310": "Metromedellín", "0027015330": "Olaya Herrera"}
ESTACIONES_DEFAULT = tuple(ESTACIONES_ACTIVAS)
FECHA_INICIO_DEFAULT = "2026-09-30T18:00:00"  # último recurso si no hay CSV crudo ni proxy


DOMINIO = "www.datos.gov.co"


def _get_client(username: str | None, password: str | None, app_token: str | None = None) -> Socrata:
    """Crea cliente Socrata. username/password son opcionales si hay app_token."""
    return Socrata(
        DOMINIO,
        app_token,
        username=username,
        password=password,
        timeout=120,
    )


def _leer_ultimo_ts(codigo: str) -> str:
    """Lee el último fechaobservacion del CSV histórico de la estación.
    Si no existe, usa (último timestamp del proxy - 72 h) para no perder el histórico.
    Si el proxy tampoco existe, devuelve FECHA_INICIO_DEFAULT."""
    path = DATA_RAW_DIR / f"historico_{codigo}.csv"
    if path.exists():
        try:
            df = pd.read_csv(path, usecols=["fechaobservacion"])
            if df.empty:
                return FECHA_INICIO_DEFAULT
            df["fechaobservacion"] = pd.to_datetime(df["fechaobservacion"], format="ISO8601", errors="coerce")
            df = df.dropna(subset=["fechaobservacion"])
            if df.empty:
                return FECHA_INICIO_DEFAULT
            return df["fechaobservacion"].max().strftime("%Y-%m-%dT%H:%M:%S")
        except Exception:
            return FECHA_INICIO_DEFAULT

    # Fallback: punto de partida seguro desde el proxy existente
    proxy_path = DATA_PROCESSED_DIR / "proxy_q_la_honda.csv"
    if proxy_path.exists():
        try:
            proxy = pd.read_csv(proxy_path, parse_dates=["timestamp"])
            if not proxy.empty:
                ts = proxy["timestamp"].max() - timedelta(hours=72)
                # Redondear a la hora
                ts = ts.floor("h")
                return ts.strftime("%Y-%m-%dT%H:%M:%S")
        except Exception as e:
            print(f"[actualizar_ahora] no se pudo leer el proxy para el punto de partida: {e}", file=sys.stderr)

    return FECHA_INICIO_DEFAULT


def _append_sin_duplicados(codigo: str, df_nuevo: pd.DataFrame) -> int:
    """Append al CSV histórico evitando duplicados por estación, sensor y timestamp.

    La deduplicación usa (fechaobservacion, codigoestacion, codigosensor) porque
    una estación puede tener varios sensores (ej. Olaya 240 y 257) compartiendo
    timestamp. Se normalizan los códigos a string sin ceros a la izquierda para
    evitar conflictos de dtype (CSV leído como int vs. API que devuelve str).
    El lote nuevo también se deduplica (incluso si el CSV aún no existe), y el
    conteo se hace contra las claves ya guardadas, así que nunca es negativo.
    Devuelve número de filas nuevas añadidas.
    """
    path = DATA_RAW_DIR / f"historico_{codigo}.csv"
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    def _normalizar(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Códigos como string sin ceros a la izquierda (la API y el CSV difieren en dtype)
        for c in ("codigoestacion", "codigosensor"):
            if c in df.columns:
                df[c] = df[c].astype(str).str.lstrip("0")
        if "fechaobservacion" in df.columns:
            df["fechaobservacion"] = pd.to_datetime(df["fechaobservacion"], format="ISO8601", errors="coerce")
        return df

    df_nuevo = _normalizar(df_nuevo)
    df_existente = (
        _normalizar(pd.read_csv(path, dtype={"codigoestacion": str, "codigosensor": str}))
        if path.exists()
        else None
    )

    # Clave de deduplicación: timestamp + estación + sensor
    key_cols = [
        c
        for c in ("fechaobservacion", "codigoestacion", "codigosensor")
        if c in df_nuevo.columns and (df_existente is None or c in df_existente.columns)
    ]
    if not key_cols:
        # Esquema inesperado: sin clave no se puede deduplicar; se agrega todo.
        df_nuevo.to_csv(path, mode="a" if df_existente is not None else "w",
                        header=df_existente is None, index=False)
        return len(df_nuevo)

    if df_existente is None:
        df_combinado = df_nuevo.drop_duplicates(subset=key_cols, keep="last")
        n_antes = 0
    else:
        df_combinado = pd.concat([df_existente, df_nuevo], ignore_index=True)
        df_combinado = df_combinado.drop_duplicates(subset=key_cols, keep="last")
        n_antes = len(df_existente.drop_duplicates(subset=key_cols))
    df_combinado.to_csv(path, index=False)
    return len(df_combinado) - n_antes


def _consultar_paginado(client, dataset_id: str, where: str, page_size: int = 5000) -> list:
    """Consulta Socrata paginando por offset hasta que una página traiga < page_size filas."""
    resultados = []
    offset = 0
    while True:
        pagina = client.get(
            dataset_id,
            where=where,
            order=":id",
            limit=page_size,
            offset=offset,
        )
        if not pagina:
            break
        resultados.extend(pagina)
        if len(pagina) < page_size:
            break
        offset += page_size
    return resultados


def _ejecutar_script(script_relativo: str) -> tuple[bool, str]:
    """Ejecuta un script del pipeline como subprocess.
    Devuelve (ok, output/error). El detalle completo va a stderr; al dashboard
    solo se devuelve un mensaje corto sin trazas."""
    script_path = BASE_DIR / script_relativo
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,  # el código de salida se revisa abajo
        )
        if result.returncode != 0:
            print(
                f"[actualizar_ahora] {script_relativo} falló (code {result.returncode}): {result.stderr[:2000]}",
                file=sys.stderr,
            )
            return False, f"Falló el paso {Path(script_relativo).stem}"
        return True, result.stdout
    except subprocess.TimeoutExpired:
        print(f"[actualizar_ahora] {script_relativo} timeout (>120s)", file=sys.stderr)
        return False, f"El paso {Path(script_relativo).stem} tardó demasiado"
    except Exception as e:
        print(f"[actualizar_ahora] {script_relativo} error: {e}", file=sys.stderr)
        return False, f"El paso {Path(script_relativo).stem} no pudo ejecutarse"


def _ejecutar_pipeline() -> str | None:
    """Corre 04 -> 06 -> 09. Si un paso falla, restaura los archivos que lee el dashboard
    y devuelve el mensaje de error; None si todo salió bien."""
    with tempfile.TemporaryDirectory() as tmp:
        respaldos = [
            shutil.copy2(DATA_PROCESSED_DIR / nombre, tmp)
            for nombre in ("proxy_q_la_honda.csv", "dataset_6h.csv", "log_gateway_simulado.csv")
            if (DATA_PROCESSED_DIR / nombre).exists()
        ]
        for script in ("04_scs_cn_proxy", "06_etl_features", "09_gateway_simulado"):
            ok, salida = _ejecutar_script(f"simulate/{script}.py")
            if not ok:
                for respaldo in respaldos:
                    shutil.copy2(respaldo, DATA_PROCESSED_DIR)
                return salida
    return None


def _regenerar_bd_sqlite() -> None:
    """Regenera data/processed/centinela.db tabla 'lecturas' desde log_gateway_simulado.csv."""
    LOG_PATH = DATA_PROCESSED_DIR / "log_gateway_simulado.csv"
    if not LOG_PATH.exists():
        raise FileNotFoundError(f"No existe {LOG_PATH}")

    df = pd.read_csv(LOG_PATH, parse_dates=["timestamp"])
    # Añadir columna actualizado_en
    df["actualizado_en"] = pd.Timestamp.now()

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        # Reemplazar contenido completo (DROP + CREATE)
        df.to_sql("lecturas", conn, if_exists="replace", index=False)
        # Índice para consultas por timestamp
        conn.execute("CREATE INDEX IF NOT EXISTS idx_lecturas_ts ON lecturas(timestamp)")


def _asegurar_db_sembrada() -> None:
    """Si la BD no existe, la siembra desde el log actual del repo."""
    if not DB_PATH.exists():
        _regenerar_bd_sqlite()


def _ultima_lectura_csv(codigo: str) -> str:
    """Última fechaobservacion del CSV crudo de la estación ('' si no hay CSV o datos)."""
    path = DATA_RAW_DIR / f"historico_{codigo}.csv"
    if not path.exists():
        return ""
    ult = pd.to_datetime(pd.read_csv(path, usecols=["fechaobservacion"])["fechaobservacion"], format="ISO8601", errors="coerce").max()
    return ult.strftime("%Y-%m-%d %H:%M") if pd.notna(ult) else ""


def _error(publico: str, detalle: str | None = None) -> dict[str, Any]:
    """Loguea el detalle a stderr y devuelve un mensaje corto al dashboard."""
    if detalle:
        print(f"[actualizar_ahora] {detalle}", file=sys.stderr)
    return {"ok": False, "error": publico}


def actualizar_ahora(estaciones: tuple[str, ...] = ESTACIONES_DEFAULT) -> dict[str, Any]:
    """Ejecuta el flujo completo de actualización en vivo.
    Devuelve dict con ok=True/False y detalles o error.
    """
    inicio = time.time()

    # 1. Credenciales: app_token es suficiente para datos abiertos
    username = os.environ.get("SODAPY_USERNAME") or None
    password = os.environ.get("SODAPY_PASSWORD") or None
    app_token = os.environ.get("SODAPY_APP_TOKEN")

    if not app_token and not (username and password):
        return _error("Falta SODAPY_APP_TOKEN en los secrets")

    # 2. Cliente Socrata
    try:
        client = _get_client(username, password, app_token)
    except Exception as e:
        return _error("No se pudo conectar con Socrata", f"Error creando cliente Socrata: {e}")

    # 3. Detectar campo de código (reusando lógica de 02)
    try:
        cols = inspecciona(client, DATASET_HISTORICO)
        campo_codigo = detecta_campo_codigo(cols)
        if campo_codigo is None:
            return _error("No se detectó campo de código de estación en dataset histórico")
    except Exception as e:
        return _error("No se pudo inspeccionar el dataset", f"Error inspeccionando dataset: {e}")

    # 4. Para cada estación, consultar rango [último_ts, ahora] con paginación
    filas_nuevas_por_estacion = {}
    ultima_lectura_por_estacion = {}
    ahora = datetime.now(ZoneInfo("America/Bogota")).strftime("%Y-%m-%dT%H:%M:%S")

    for codigo in estaciones:
        try:
            ultimo_ts = _leer_ultimo_ts(codigo)
            if ultimo_ts >= ahora:
                filas_nuevas_por_estacion[codigo] = 0
                ultima_lectura_por_estacion[codigo] = ultimo_ts
                continue

            # Construir where clause con candidatos de código
            where_base = " or ".join(
                f"{campo_codigo}='{cand}'" for cand in candidatos_codigo(codigo)
            )
            where_rango = (
                f"({where_base}) and fechaobservacion between '{ultimo_ts}' and '{ahora}'"
            )

            resultados = _consultar_paginado(client, DATASET_HISTORICO, where_rango)

            if resultados:
                df_nuevo = pd.DataFrame.from_records(resultados)
                filas_nuevas_por_estacion[codigo] = _append_sin_duplicados(codigo, df_nuevo)
            else:
                filas_nuevas_por_estacion[codigo] = 0
            # Última lectura guardada, haya o no filas nuevas (transparencia por estación)
            ultima_lectura_por_estacion[codigo] = _ultima_lectura_csv(codigo)

        except Exception as e:
            return _error(f"Error consultando estación {codigo}", f"Error consultando estación {codigo}: {e}")

    # 5. Ejecutar pipeline en orden
    error = _ejecutar_pipeline()
    if error:
        return {"ok": False, "error": error}

    # 6. Regenerar BD SQLite
    try:
        _regenerar_bd_sqlite()
    except Exception as e:
        return _error("Error regenerando la base de datos", f"Error regenerando BD SQLite: {e}")

    # 7. Obtener última lectura del log regenerado
    LOG_PATH = DATA_PROCESSED_DIR / "log_gateway_simulado.csv"
    ultima_lectura = ""
    try:
        df_log = pd.read_csv(LOG_PATH, usecols=["timestamp"], parse_dates=["timestamp"])
        if not df_log.empty:
            ultima_lectura = df_log["timestamp"].max().strftime("%Y-%m-%d %H:%M")
    except Exception as e:  # capturar todo es intencional
        return _error("No se pudo leer el log actualizado", f"Error leyendo el log: {e}")

    return {
        "ok": True,
        "filas_nuevas_por_estacion": filas_nuevas_por_estacion,
        "ultima_lectura_por_estacion": ultima_lectura_por_estacion,
        "ultima_lectura": ultima_lectura,
        "segundos": round(time.time() - inicio, 1),
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    resultado = actualizar_ahora()
    print(json.dumps(resultado, ensure_ascii=False, indent=2))
    sys.exit(0 if resultado["ok"] else 1)
