# DX Audit: CentineLA

**Perspective**: Developer Experience Engineer
**Date**: 2026-12-22
**Plan**: no hay plan; se auditó el repo completo en `221bda8`. Los números de línea son de ese commit.

> **Estado al cierre del 2026-12-22:** corregidos los críticos 1, 2 y 5 (sin `--force` en `08`), la recomendación 7 y la parte de documentación del crítico 4. Lo demás sigue abierto.

## Plan Summary

Pipeline de scripts numerados (IDEAM, proxy SCS-CN, RandomForest, gateway simulado) con un tablero en Streamlit. El clon trae datos y modelo, así que el tablero abre sin correr nada. Los problemas aparecen al regenerar datos.

## Files Reviewed

| File | DX Role | Risk |
|------|---------|------|
| `README.md` | Referencia y orden de ejecución | Medio |
| `ONBOARDING.md` | Primer contacto | Alto |
| `CENTINELA_CONTEXTO_TECNICO.md` | Decisiones y contexto | Bajo |
| `.env.example`, `requirements*.txt`, `ruff.toml` | Configuración | Medio |
| `scripts/01`, `scripts/02` | Descarga IDEAM | Medio |
| `simulate/04`, `06`, `08`, `09` | Sobrescriben datos y modelo | Alto |
| `simulate/11_actualizar_ahora.py` | Actualización en vivo | Alto |
| `simulate/05`, `07`, `10`, `12` | Análisis | Bajo |
| `dashboard/app.py` | Interfaz | Medio |
| `dashboard/_check_fixes.py`, `tests/` | Verificación | Medio |

## Verdict: APPROVE WITH CHANGES

## Critical Issues (Must Fix)

| # | Issue | Impact on Developer | Fix |
|---|-------|---------------------|-----|
| 1 | Correr `04` a mano reescribe el proxy solo con lo que haya en `data/raw` (`04:249-260`); la fusión con el histórico vive en `11`. | Reproducido con los crudos de este equipo: 193 filas en vez de 85.738. `ONBOARDING.md:228` recomienda justo eso. | Que `04` se niegue a acortar la serie sin `--force`, o mover la fusión a `04`. |
| 2 | "Actualizar ahora" sobrescribe el proxy antes de fusionar y no lo restaura si algo falla (`11:349-368`). | Reproducido: con un fallo en la fusión, el proxy pasó de 85.738 a 72 filas, mientras el tablero dice "Se mantienen los últimos datos guardados". | Escribir en temporales y reemplazar al final. |
| 3 | `_check_fixes.py:74` falla en Windows al redirigir la salida (`UnicodeEncodeError`). `02:395` tiene el mismo riesgo, antes de escribir `GAPS_*.txt`. | Parece que el proyecto está roto al usar `> log.txt`. | `sys.stdout.reconfigure(encoding="utf-8")`. |
| 4 | `ONBOARDING.md:142, 226` dice que el tablero no lee `.env`; sí lo lee, vía `11` → `02:35`. | Se duplica el secreto en `secrets.toml`. Además, `SODAPY_APP_TOKEN=` vacío en `.env` anula el token de los secrets (`app.py:1649`). | Corregir el documento y asignar desde secrets si la variable está vacía. |
| 5 | Ningún script usa `argparse`: pedir `--help` lo ejecuta. | `08 --help` reentrena y sobrescribe `clf_6h.joblib`. | `argparse` mínimo en `02`, `04`, `06`, `08` y `09`; `--force` en `08`. |

## Recommendations

| # | Issue | Why | Fix |
|---|-------|-----|-----|
| 1 | Se registran los primeros 2.000 caracteres del stderr (`11:223`). | La causa de una traza va al final, y el detalle de `09` sale por stdout. | Registrar el final del stderr y el stdout. |
| 2 | `python simulate/11_actualizar_ahora.py` sale con 0 sin hacer nada. | Parece que actualizó. | Agregar bloque `__main__`. |
| 3 | `01` y `02` salen con 0 aunque falten datos (`01:67-69`, `02:318-404`). | `02` reemplaza un CSV completo por uno con huecos antes de advertirlo. | Código distinto de 0 y no reemplazar si hay huecos. |
| 4 | No hay CI. | Nada corre las pruebas al publicar. | Workflow con `ruff` y `pytest`. |
| 5 | El README dice Python 3.14 y este `.venv` usa 3.12.10. | No se sabe cuál es la versión probada. | Definir una. |
| 6 | `origin/master` y `deploy/master` divergen. | Hay arreglos solo en `deploy`. | Definir el remoto oficial y unificar. |
| 7 | `ONBOARDING.md` traía detalles del equipo local. | No aportan a quien clona el repo. | Quitarlos (hecho). |
| 8 | Tras reentrenar, `10` puede responder "NO editar app.py" porque compara contra el modelo viejo (`10:125-134`). | Contradice al README. | Unificar el procedimiento. |

## Nice-to-Haves

| # | Suggestion | Rationale |
|---|------------|-----------|
| 1 | Unificar la numeración de fases. | "Fase 3" nombra el tablero y también los sensores. |
| 2 | Comandos de Linux/macOS en el README. | Solo trae PowerShell. |
| 3 | Documentar los archivos que necesita `12`. | En este equipo faltan. |
| 4 | Salida `--json` en `10`. | Evita copiar métricas a mano. |
| 5 | Avisar que "Actualizar ahora" modifica CSV versionados. | Ensucia `git status`. |

## Error Message Audit

| Error Scenario | Current Message | What Developer Needs | Suggested Message |
|----------------|-----------------|----------------------|-------------------|
| Sin credencial, tablero | `Falta SODAPY_APP_TOKEN en los secrets` | Saber que `.env` también sirve | `Falta la credencial de datos.gov.co. Llena SODAPY_APP_TOKEN en .env (local) o en los secrets (Streamlit Cloud).` |
| Token malo o sin red, tablero | `No se pudo inspeccionar el dataset` | Distinguir credencial de conexión | `datos.gov.co rechazó el token.` / `Sin conexión con datos.gov.co.` |
| Sin red, `01` y `02` | Traza de `requests` | Causa y siguiente paso | `No hay respuesta de datos.gov.co. Revisa la conexión e intenta de nuevo.` |
| Sin crudos, `04` | `No hay ningun archivo historico en data/raw/ - revisa la conexion con IDEAM.` | El comando que falta | `Faltan los históricos. Corre: python scripts/02_pull_historico.py 0027015290 0027015310 0027015330` |
| Falta el modelo, `09` | `No existe: …clf_6h.joblib` | Cómo recuperarlo | `… Recupéralo con: git checkout -- simulate/models/clf_6h.joblib` |
| Falta el modelo, tablero | `Vista Operador limitada` | La vista completa se oculta | `Vista Operador no disponible: falta clf_6h.joblib.` |

## Developer Journey

- **Primer uso:** comandos y rutas correctos desde cualquier carpeta. El primer tropiezo es la credencial, por la contradicción entre documentos.
- **Uso diario:** "Actualizar ahora" no dice si falló el token, la red o el pipeline. Depurar a mano lleva al crítico 1.
- **Uso avanzado:** reentrenar exige correr `08`, `09` y `10` y copiar cifras a mano. No hay flags ni forma documentada de deshacer.

## Verdict Details

- Error Quality: CONCERNS — trazas crudas y causas ocultas.
- Defaults & Config: CONCERNS — un token vacío en `.env` anula el de los secrets.
- Keyboard Experience: CONCERNS — no hay `--help`, y pedirlo ejecuta el script.
- Discoverability: CONCERNS — `ONBOARDING.md` contradice al README.
- Workflow Integration: CONCERNS — sin CI, y varios fallos parciales salen con código 0.

**Sin verificar:** instalación limpia, Linux, Python 3.14, la respuesta real de datos.gov.co a un token inválido y el tablero en un navegador.
