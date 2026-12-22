# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Bairon Nicolás Calle Rivera
"""Tests del dashboard: calendario, simulador y criterio de umbrales."""

import importlib.util
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

BASE_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location("app", BASE_DIR / "dashboard" / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_umbrales_inclusivos(app):
    # El semáforo, el gateway y 10_metricas_ternario.py usan proba >= umbral.
    assert app.clasificar_estado(0.2999) == "NORMAL"
    assert app.clasificar_estado(0.30) == "PRECAUCIÓN"
    assert app.clasificar_estado(0.6999) == "PRECAUCIÓN"
    assert app.clasificar_estado(0.70) == "ALERTA"


def test_calendario_dias_sin_lecturas_en_gris(app):
    ts = pd.to_datetime(["2026-10-01 10:00", "2026-10-03 10:00", "2026-10-03 11:00"])
    log = pd.DataFrame({"timestamp": ts, "estado": ["NORMAL", "ALERTA", "NORMAL"]})
    html = app._calendario_html(log, n_dias=3)
    assert '2026-10-01 · Sin alerta"' in html
    assert '2026-10-02 · Sin datos"' in html
    assert '2026-10-03 · Alerta roja"' in html


def test_simulador_acumulados_coherentes(app):
    valores = {"sim_p1": 2, "sim_r3": 6, "sim_r6": 12, "sim_r12": 18, "sim_r24": 30, "sim_r48": 54}
    x, ajustado = app.features_simulador(valores, pd.Timestamp("2026-10-01 14:00"))
    assert not ajustado
    assert list(x) == app.FEATURE_COLS
    assert x["roll_sum_24h"] == 30 and x["P_basin"] == 2
    assert x["lag_1h"] == pytest.approx((6 - 2) / 2)
    assert x["lag_24h"] == pytest.approx((54 - 30) / 24)
    assert x["Q_actual"] == pytest.approx(app._q_scs(30))
    assert x["hora_dia"] == 14 and x["mes"] == 10


def test_simulador_ajusta_acumulados_incoherentes(app):
    valores = {"sim_p1": 10, "sim_r3": 5, "sim_r6": 5, "sim_r12": 5, "sim_r24": 5, "sim_r48": 5}
    x, ajustado = app.features_simulador(valores, pd.Timestamp("2026-10-01 14:00"))
    assert ajustado
    assert x["roll_sum_3h"] == 10 and x["roll_sum_48h"] == 10


def test_q_scs_coincide_con_abstraccion_inicial(app):
    ia = 0.2 * ((25400 / app.CN) - 254)
    assert app._q_scs(ia) == 0.0
    assert app._q_scs(ia + 10) > 0


def test_marcador_del_medidor_tiene_estilo(app):
    # El marcador del gauge debe usar la clase que define el CSS (antes era invisible).
    assert 'class="mk"' in app._gauge_html(0.5)
    assert ".cl-gauge .mk{" in app.CSS_GLOBAL


def test_fecha_sin_lecturas_no_oculta_el_simulador():
    import datetime as dt

    from streamlit.testing.v1 import AppTest

    log = pd.read_csv(BASE_DIR / "data" / "processed" / "log_gateway_simulado.csv", parse_dates=["timestamp"])
    con_datos = set(log["timestamp"].dt.date)
    dias = pd.date_range(min(con_datos), max(con_datos), freq="D").date
    sin_datos = [d for d in dias if d not in con_datos]
    if not sin_datos:
        pytest.skip("el log no tiene días sin lecturas")

    at = AppTest.from_file(str(BASE_DIR / "dashboard" / "app.py"), default_timeout=180).run()
    at.sidebar.radio[0].set_value("Vista Operador (JAC)").run()
    fecha = next(d for d in at.date_input if d.label == "Seleccionar fecha")
    fecha.set_value(dt.date.fromisoformat(str(sin_datos[-1]))).run()
    assert not at.exception
    assert any("Sin lecturas" in w.value for w in at.warning)
    assert any(b.label == "Simular" for b in at.button)


def test_etiquetas_de_estado(app):
    etiquetas = {e: ui["etiqueta"] for e, ui in app.ESTADO_UI.items()}
    assert etiquetas == {"NORMAL": "Sin alerta", "PRECAUCIÓN": "Precaución", "ALERTA": "Alerta roja"}
    assert "Alerta roja" in app._pill("ALERTA", "Alerta roja")
    assert app.ESTADO_UI["ALERTA"]["pill_txt"] in app._pill("ALERTA", "Alerta roja")


def test_consulta_muestra_alerta_roja_con_su_color():
    import datetime as dt

    from streamlit.testing.v1 import AppTest

    log = pd.read_csv(BASE_DIR / "data" / "processed" / "log_gateway_simulado.csv", parse_dates=["timestamp"])
    fila = log[log["estado"] == "ALERTA"].iloc[-1]

    at = AppTest.from_file(str(BASE_DIR / "dashboard" / "app.py"), default_timeout=180).run()
    at.sidebar.radio[0].set_value("Vista Operador (JAC)").run()
    next(d for d in at.date_input if d.label == "Seleccionar fecha").set_value(
        dt.date.fromisoformat(str(fila["timestamp"].date()))
    ).run()
    next(s for s in at.selectbox if s.label == "Hora (hora local)").set_value(fila["timestamp"].strftime("%H:%M")).run()
    assert not at.exception
    estado = next(m.value for m in at.markdown if m.value.startswith("**Estado de alerta:**"))
    assert "Alerta roja" in estado and "#ff6b5e" in estado



def test_mapa_ilustrativo_y_leyenda(app):
    # Mapa original: 3 anclas y 5 nodos interpolados, de la cuenca alta a la baja
    nodos = app.interpolar_nodos(app.ANCLAS, app.N_NODOS)
    assert len(nodos) == 5
    assert (nodos[0]["lat"], nodos[0]["lon"]) == (app.ANCLAS[0]["lat"], app.ANCLAS[0]["lon"])
    assert (nodos[-1]["lat"], nodos[-1]["lon"]) == (app.ANCLAS[-1]["lat"], app.ANCLAS[-1]["lon"])
    # El respaldo sin internet se dibuja sin errores y la leyenda explica los puntos
    app._mapa_estatico(app.ANCLAS, nodos, "ALERTA")
    html = app._leyenda_mapa_html("ALERTA")
    assert "Nodo de monitoreo ilustrativo" in html and "Recorrido de la quebrada" in html


def test_lluvia_acumulada_no_suma_una_hora_de_mas(app):
    proxy = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=1000, freq="1h"), "P_basin": 1.0})
    assert app._lluvia_acumulada(proxy)[:3] == (24.0, 168.0, 720.0)


def test_datos_viejos_no_se_muestran_como_estado_actual(app):
    lectura = pd.Timestamp("2026-10-12 23:00")
    assert app._antiguedad_datos(lectura, lectura + pd.Timedelta(hours=app.HORAS_DATOS_VIGENTES)) == ""
    assert app._antiguedad_datos(lectura, lectura + pd.Timedelta(hours=40)) == "40 horas"
    assert app._antiguedad_datos(lectura, pd.Timestamp("2026-12-22 10:00")) == "70 días"

    vigente = app._hero_html("NORMAL", 0.1, "12-oct-2026 23:00")
    viejo = app._hero_html("NORMAL", 0.1, "12-oct-2026 23:00", "70 días")
    assert "SIN ALERTA" in vigente and "Monitoreo activo" in vigente
    assert "DATOS DESACTUALIZADOS" in viejo and "hace 70 días" in viejo
    assert "SIN ALERTA" not in viejo and "Monitoreo activo" not in viejo
    assert app.ESTADO_UI["NORMAL"]["color"] not in viejo
