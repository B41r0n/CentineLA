# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Bairon Nicolás Calle Rivera
"""--help debe mostrar la ayuda sin ejecutar el script (08 reentrenaría el modelo)."""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS = [
    "scripts/01_buscar_estaciones.py", "scripts/02_pull_historico.py",
    "simulate/04_scs_cn_proxy.py", "simulate/05_validar_proxy_eventos.py", "simulate/06_etl_features.py",
    "simulate/07_entrenar_modelo_6h.py", "simulate/08_clasificador_6h.py", "simulate/09_gateway_simulado.py",
    "simulate/10_metricas_ternario.py", "simulate/11_actualizar_ahora.py",
    "simulate/12_variabilidad_lluvia.py",
]


def test_help_no_ejecuta_ningun_script(tmp_path):
    # En una copia sin datos: si algún script ignorara --help, aquí no puede dañar nada.
    for carpeta in ("scripts", "simulate"):
        shutil.copytree(BASE_DIR / carpeta, tmp_path / carpeta, ignore=shutil.ignore_patterns("models", "__pycache__"))
    # Salida redirigida con la codificación de Windows: los textos tienen "≥" y "→".
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "HTTPS_PROXY": "http://127.0.0.1:9"}

    def ayuda(script):
        cmd = [sys.executable, str(tmp_path / script), "--help"]
        return subprocess.run(cmd, capture_output=True, env=env, check=False, timeout=50)

    with ThreadPoolExecutor(4) as pool:
        for script, r in zip(SCRIPTS, pool.map(ayuda, SCRIPTS), strict=True):
            assert r.returncode == 0, (script, r.stderr[-500:])
            assert r.stdout.startswith(b"usage:"), script
    assert not (tmp_path / "data").exists()
