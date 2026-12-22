# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Bairon Nicolás Calle Rivera
"""Regenerar o actualizar el proxy nunca debe perder el histórico."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

SIMULATE_DIR = Path(__file__).resolve().parent.parent / "simulate"
METRO, OLAYA = "0027015310", "0027015330"


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, SIMULATE_DIR / f"{nombre}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def p04(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SIMULATE_DIR))
    monkeypatch.setattr(sys, "argv", ["04_scs_cn_proxy.py"])
    mod = _cargar("04_scs_cn_proxy")
    mod.DATA_RAW_DIR = tmp_path / "raw"
    mod.DATA_RAW_DIR.mkdir()
    mod.HISTORICO_FILES = [mod.DATA_RAW_DIR / nombre for nombre in mod.STATION_META]
    mod.DATA_PROCESSED_DIR = tmp_path
    return mod


def _crudo(p04, codigo, inicio, fin, mm=1.0):
    ts = pd.date_range(inicio, fin, freq="1h")
    pd.DataFrame(
        {"fechaobservacion": ts, "codigoestacion": codigo, "codigosensor": 240, "valorobservado": mm}
    ).to_csv(p04.DATA_RAW_DIR / f"historico_{codigo}.csv", index=False)


def _correr(p04):
    p04.main()
    return pd.read_csv(p04.DATA_PROCESSED_DIR / "proxy_q_la_honda.csv", parse_dates=["timestamp"]).set_index("timestamp")


def test_crudos_parciales_no_recortan_el_historico(p04):
    for codigo in (METRO, OLAYA):
        _crudo(p04, codigo, "2026-01-01", "2026-03-31 23:00")
    completo = _correr(p04)

    # Caso real: data/raw solo tiene los últimos días y alguien corre 04 a mano.
    for codigo in (METRO, OLAYA):
        _crudo(p04, codigo, "2026-03-29", "2026-04-02 23:00")
    despues = _correr(p04)

    assert despues.index.min() == completo.index.min()
    assert despues.index.max() == pd.Timestamp("2026-04-02 23:00")
    assert len(despues) == len(completo) + 48
    # El acumulado se recalcula sobre la serie fusionada: no se reinicia en la costura.
    assert (despues.loc["2026-01-02":, "P_acc_24h"] == 24).all()


def test_estacion_atrasada_recupera_sus_horas(p04):
    _crudo(p04, METRO, "2026-01-01", "2026-01-20 23:00", mm=2.0)
    _crudo(p04, OLAYA, "2026-01-01", "2026-01-15 23:00", mm=4.0)
    assert (_correr(p04)["n_estaciones_disponibles"] == 1).sum() == 5 * 24

    # Olaya se pone al día 5 días después; los crudos ya no tienen el inicio de la serie.
    _crudo(p04, METRO, "2026-01-14", "2026-01-20 23:00", mm=2.0)
    _crudo(p04, OLAYA, "2026-01-14", "2026-01-20 23:00", mm=4.0)
    despues = _correr(p04)
    assert len(despues) == 20 * 24
    assert (despues["n_estaciones_disponibles"] == 2).all()
    assert (despues["P_basin"] == 3.0).all()


def test_no_reemplaza_horas_que_tenian_mas_estaciones(p04):
    # Sin el crudo de una estación (p. ej. Pajarito, suspendida) se conserva el promedio anterior.
    _crudo(p04, METRO, "2026-01-01", "2026-01-03 23:00", mm=2.0)
    _crudo(p04, OLAYA, "2026-01-01", "2026-01-03 23:00", mm=4.0)
    antes = _correr(p04)
    (p04.DATA_RAW_DIR / f"historico_{OLAYA}.csv").unlink()
    pd.testing.assert_frame_equal(_correr(p04), antes)


def test_volver_a_correr_no_cambia_ni_un_decimal(p04):
    # Si no, cada actualización reescribe miles de líneas del CSV versionado solo por redondeo.
    for i, codigo in enumerate((METRO, OLAYA)):
        ts = pd.date_range("2026-01-01", periods=2000, freq="1h")
        mm = [((k * 7 + i) % 97) / 30 for k in range(len(ts))]
        pd.DataFrame(
            {"fechaobservacion": ts, "codigoestacion": codigo, "codigosensor": 240, "valorobservado": mm}
        ).to_csv(p04.DATA_RAW_DIR / f"historico_{codigo}.csv", index=False)
    salida = p04.DATA_PROCESSED_DIR / "proxy_q_la_honda.csv"
    _correr(p04)
    antes = salida.read_bytes()
    for codigo in (METRO, OLAYA):
        _crudo(p04, codigo, "2026-03-25", "2026-03-25 07:00", mm=0.0)  # crudos parciales, dentro de la serie
    p04.HISTORICO_FILES = p04.HISTORICO_FILES[1:2]  # una sola estación: no reemplaza nada
    _correr(p04)
    assert salida.read_bytes() == antes


@pytest.mark.parametrize("falla", ["04_scs_cn_proxy", "06_etl_features", "09_gateway_simulado"])
def test_si_falla_un_paso_los_datos_quedan_como_estaban(tmp_path, monkeypatch, falla):
    act = _cargar("11_actualizar_ahora")
    act.DATA_PROCESSED_DIR, act.DATA_RAW_DIR = tmp_path, tmp_path / "raw"
    monkeypatch.setenv("SODAPY_APP_TOKEN", "ficticio")
    monkeypatch.setattr(act, "Socrata", lambda *a, **k: None)
    monkeypatch.setattr(act, "inspecciona", lambda *a: ["codigoestacion"])
    monkeypatch.setattr(act, "_consultar_paginado", lambda *a, **k: [])

    archivos = [tmp_path / f for f in ("proxy_q_la_honda.csv", "dataset_6h.csv", "log_gateway_simulado.csv")]
    for f in archivos:
        f.write_text("timestamp,P_basin\n2026-01-01 00:00:00,1.0\n", encoding="utf-8")
    antes = [f.read_bytes() for f in archivos]

    def script(relativo):
        # Cada paso deja su salida a medias antes de fallar.
        for f in archivos:
            f.write_text("timestamp,P_basin\n", encoding="utf-8")
        return (False, "Falló el paso") if falla in relativo else (True, "")

    monkeypatch.setattr(act, "_ejecutar_script", script)
    assert act.actualizar_ahora() == {"ok": False, "error": "Falló el paso"}
    assert [f.read_bytes() for f in archivos] == antes
