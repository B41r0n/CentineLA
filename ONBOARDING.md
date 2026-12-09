# Onboarding · CentineLA

> Generado el 2026-12-04 a partir del README, la documentación y el código. Fuente de verdad: el código.

## 1. Resumen

**CentineLA** es un sistema de alerta temprana de crecientes súbitas para la **Quebrada La Honda** (Comuna 4 Aranjuez, Medellín). Hoy implementa la línea de datos **IDEAM (datos.gov.co) → proxy hidrológico SCS-CN → modelo de ML (RandomForest) → gateway simulado → dashboard Streamlit**. La capa física (LoRa, sensores, cámaras, gateway RPi4) **no está implementada**; solo hay un diseño propuesto (README §10).

- **Autoría y origen:** proyecto individual de Bairon Nicolás Calle Rivera (ITM, Territorio INN 2026, Reto #7). **No es un proyecto de REDIHOS**: está en la carpeta del workspace pero el índice de `Vscode/CLAUDE.md` lo marca como "sin documentar todavía". Quién lo mantiene dentro de REDIHOS: no documentado (ver Preguntas abiertas).
- **Usuarios previstos:** vista pública (comunidad) y vista operador/JAC (Junta de Acción Comunal) dentro del dashboard.
- **Estado:** prototipo funcional. Último commit: `4dc7425` (2026-10-19, "docs: fix typo in RandomForestClassifier section header in README"), rama `master`. Datos hasta 2026-10-12. Árbol de trabajo limpio al momento de redactar.
- **Producción:** el README menciona despliegue en **Streamlit Cloud** (plan gratuito, sin disco persistente) pero **no da la URL**. No hay despliegue en el servidor `192.168.1.250` documentado.
- **Licencia:** AGPL-3.0 (antes MIT hasta el commit `c5fc5a2`).
- **Documentos clave:** `README.md` (1256 líneas, la referencia completa) y `CENTINELA_CONTEXTO_TECNICO.md` (contexto para asistentes de código, decisiones y lecciones). No hay `CLAUDE.md`/`AGENTS.md`/`docs/` propios del proyecto.

## 2. Stack y versiones

| Componente | Tecnología | Versión | Fuente |
| --- | --- | --- | --- |
| Lenguaje | Python | >= 3.12 (el README dice que se prueba con 3.14; en esta máquina `python --version` da 3.12.10) | README §8.1, `ruff.toml` (`target-version = "py312"`) |
| Dashboard | Streamlit | 1.59.1 | `requirements.txt` |
| Mapa | folium / streamlit-folium | 0.20.0 / 0.27.2 | `requirements.txt` |
| Gráficos | plotly / matplotlib / altair | 6.9.0 / 3.11.0 / 6.2.2 | `requirements.txt` |
| Datos | pandas / numpy / scipy / pyarrow | 3.0.3 / 2.5.1 / 1.18.0 / 24.0.0 | `requirements.txt` |
| ML | scikit-learn / joblib | 1.9.0 / 1.5.3 | `requirements.txt` |
| Cliente API de datos | sodapy (Socrata) | 2.2.0 | `requirements.txt` |
| Variables de entorno | python-dotenv | 1.2.3 | `requirements.txt` |
| Pruebas | pytest | >=8.0.0 (sin fijar el tope) | `requirements-dev.txt` |
| Lint | ruff | >=0.6.0, `line-length = 120` | `requirements-dev.txt`, `ruff.toml` |
| Gestor de paquetes | pip + venv | no documentado versión | README §8.1 |
| Fuente de datos externa | API Socrata `www.datos.gov.co` (IDEAM): datasets `hp9r-jxuu` (catálogo), `s54a-sgyg` (histórico), `ksew-j3zj` (cuasi tiempo real) | n/a | `scripts/*.py`, README §4 |
| Persistencia | CSV en `data/` + SQLite `centinela.db` (copia de consulta) | SQLite de la librería estándar de Python | `simulate/11_actualizar_ahora.py` |
| Despliegue | Streamlit Cloud (según README) | n/a | README §8.3, §8.4 |
| Docker / CI | **No hay** Dockerfile, docker-compose ni `.github/` | n/a | revisión del árbol |

`requirements.txt` fija **todas** las versiones con `==` (incluye dependencias transitivas). `.devcontainer/` y `.vscode/` existen pero **están vacíos** (`.vscode/` además está en `.gitignore`).

Hardware de la visión completa (no implementado): Raspberry Pi 4 + HAT RAK2287, ESP32 + SX1278, LoRa 915 MHz, JSN-SR04T, Mosquitto, OpenCV (fuente: `CENTINELA_CONTEXTO_TECNICO.md`, "Stack tecnológico").

## 3. Arquitectura y diseño

### Árbol de carpetas

```text
CentineLA/
├── README.md                      # Documentación principal (1256 líneas)
├── CENTINELA_CONTEXTO_TECNICO.md  # Decisiones, lecciones y roadmap
├── .env.example                   # Plantilla de variables (sin valores)
├── .streamlit/config.toml         # Solo tema oscuro; NO hay secrets.toml
├── requirements.txt / requirements-dev.txt / ruff.toml
├── scripts/
│   ├── 01_buscar_estaciones.py    # Catálogo IDEAM -> data/raw/estaciones_candidatas.csv
│   └── 02_pull_historico.py       # Descarga histórico por estación -> data/raw/historico_<cod>.csv
├── simulate/
│   ├── cuenca_la_honda_params.py  # Área, longitud, CN compuesto (81.1)
│   ├── 04_scs_cn_proxy.py         # Proxy SCS-CN horario -> proxy_q_la_honda.csv
│   ├── 05_validar_proxy_eventos.py# Validación exploratoria (EVENTOS_CONOCIDOS vacío)
│   ├── 06_etl_features.py         # Features, targets y split cronológico -> dataset_6h.csv
│   ├── 07_entrenar_modelo_6h.py   # 3 RandomForestRegressor (descartados)
│   ├── 08_clasificador_6h.py      # RandomForestClassifier (modelo en uso) -> models/clf_6h.joblib
│   ├── 09_gateway_simulado.py     # Streaming fila a fila -> log_gateway_simulado.csv
│   ├── 10_metricas_ternario.py    # Recall/precisión de umbrales 0.30 y 0.70
│   ├── 11_actualizar_ahora.py     # Actualización en vivo: IDEAM -> 04 -> 06 -> 09 -> SQLite
│   ├── 12_variabilidad_lluvia.py  # Diferencias de lluvia entre estaciones
│   ├── reglas_alerta.py           # Umbrales y regla de lluvia seca (fuente única)
│   └── models/clf_6h.joblib       # Modelo versionado (~43 MB)
├── dashboard/
│   ├── app.py                     # Aplicación Streamlit (vistas pública y operador)
│   └── _check_fixes.py            # Verificación del dashboard y simulador
├── tests/                         # test_append_dedup, test_dashboard, test_reglas_alerta
└── data/
    ├── raw/                       # CSV crudos (ignorados por git)
    └── processed/                 # proxy, datasets, log del gateway (parcialmente versionados)
```

### Módulos y flujo de datos

```mermaid
flowchart LR
    IDEAM["API Socrata datos.gov.co (IDEAM)"] --> S02["scripts/02_pull_historico.py"]
    IDEAM --> S11["simulate/11_actualizar_ahora.py"]
    S02 --> RAW[("data/raw historico_*.csv")]
    S11 --> RAW
    RAW --> S04["04_scs_cn_proxy"]
    S04 --> PROXY[("proxy_q_la_honda.csv")]
    PROXY --> S06["06_etl_features"]
    S06 --> DS[("dataset_6h.csv")]
    DS --> S08["08_clasificador_6h"]
    S08 --> MODEL[("models/clf_6h.joblib")]
    PROXY --> S09["09_gateway_simulado"]
    MODEL --> S09
    RULES["reglas_alerta.py"] --> S09
    S09 --> LOG[("log_gateway_simulado.csv")]
    LOG --> DASH["dashboard/app.py Streamlit"]
    PROXY --> DASH
    MODEL --> DASH
    RULES --> DASH
    DASH -- "boton Actualizar ahora" --> S11
    S11 --> DB[("centinela.db tabla lecturas")]
```

Puntos de diseño importantes:

- **Proxy SCS-CN:** promedio horario de 3 estaciones IDEAM (`P_basin`), acumulado 24 h, CN = 81.1 (supuesto de trabajo, no dato oficial). Estaciones: `0027015290` Pajarito (suspendida desde 2020-03-28), `0027015310` Metromedellín, `0027015330` Olaya Herrera (sensor 240 canónico, 257 solo QA).
- **Modelo:** `RandomForestClassifier(random_state=42, n_estimators=200, n_jobs=-1, class_weight="balanced")`, horizonte 6 h, 18 features. Los 3 regresores de `07` no superaron la persistencia y se descartaron.
- **Estados:** NORMAL `< 0.30`, PRECAUCIÓN `[0.30, 0.70)`, ALERTA `>= 0.70` (criterio `proba >= umbral`). En pantalla: Sin alerta / Precaución / Alerta roja. Antes se aplica la **regla de lluvia seca**: si `roll_sum_24h == 0`, la probabilidad se limita a 0.0066. Todo vive en `simulate/reglas_alerta.py`, importado por dashboard, `09` y `10`.
- **Split cronológico fijo** (nunca aleatorio): train hasta 2025-07-06 16:00, evaluación congelada al 2026-09-30 23:00.
- **El gateway simulado valida** que sus features en streaming coincidan con las del batch (500 timestamps, ε=1e-6); si falla, sale con código 1 sin escribir el log.
- **El dashboard lee CSV, no SQLite.** `centinela.db` es una copia para consultas externas.
- **Dependencias con otros proyectos del workspace o con `192.168.1.250`:** ninguna documentada.

## 4. Bases de datos

No hay motor de base de datos servidor. Lo que persiste:

| Qué | Dónde | Notas |
| --- | --- | --- |
| Lecturas crudas IDEAM | `data/raw/historico_<codigo>.csv` | Ignoradas por git (`.gitignore`). En este equipo solo existen las de `0027015310` y `0027015330` (~147 KB y ~1 MB); falta la de `0027015290`. |
| Proxy horario | `data/processed/proxy_q_la_honda.csv` (~3.8 MB) | Versionado |
| Dataset de entrenamiento | `data/processed/dataset_6h.csv` (~6.8 MB) | Versionado; `dataset_12h/24h` y `filas_baja_calidad.csv` se generan y no se versionan |
| Log del gateway (lo que lee el dashboard) | `data/processed/log_gateway_simulado.csv` (~3 MB) | Versionado. Columnas: `timestamp,P_basin,Q_actual,Q_lag_1h,roll_sum_24h,hora_dia,mes,proba_modelo,proba_alerta,estado` |
| Modelo | `simulate/models/clf_6h.joblib` (~43 MB) | Versionado |
| SQLite | `data/processed/centinela.db` (~5 MB) | Ignorado por git. Tabla `lecturas` (columnas del log + `actualizado_en`), índice `idx_lecturas_ts`. Se reemplaza completa en cada actualización (`if_exists="replace"`) |

- **Host/puerto/usuario/contraseña de BD:** no aplica (SQLite es un archivo local).
- **Migraciones:** no hay. Los artefactos se regeneran corriendo el pipeline (§6, paso 7).
- **Respaldos:** no documentados. Los datos procesados están en git; los crudos se pueden volver a descargar con `02_pull_historico.py`.
- **Local vs producción:** en Streamlit Cloud (plan gratuito) no hay disco persistente: al "despertar", la app vuelve a los CSV del repositorio (README §8.4). `data/raw/` no existe allí; la actualización parte del último timestamp del proxy menos 72 h.

## 5. Configuración del entorno

Las únicas variables son credenciales de **Socrata** (datos.gov.co). Se requiere **una de las dos opciones**.

| Variable | Obligatoria | Propósito | Dónde se lee |
| --- | --- | --- | --- |
| `SODAPY_APP_TOKEN` | Sí, o bien usuario+contraseña | App token de Socrata (recomendado) | `scripts/02_pull_historico.py:297`, `simulate/11_actualizar_ahora.py:285` |
| `SODAPY_USERNAME` | Alternativa al token | Usuario Socrata | `scripts/02_pull_historico.py:295`, `simulate/11_actualizar_ahora.py:283` |
| `SODAPY_PASSWORD` | Alternativa al token | Contraseña Socrata | `scripts/02_pull_historico.py:296`, `simulate/11_actualizar_ahora.py:284` |
| `WIFI_SSID`, `WIFI_PASSWORD`, `UBIDOTS_TOKEN` | No | Nodos IoT futuros; **ningún código las lee hoy** | solo `.env.example` |

- `scripts/01_buscar_estaciones.py` no usa credenciales.
- `scripts/02_pull_historico.py` llama a `load_dotenv()` (línea 35). **Ni `dashboard/app.py` ni `simulate/11_actualizar_ahora.py` llaman a `load_dotenv()`** (verificado con búsqueda en el código). El dashboard copia `SODAPY_APP_TOKEN`, `SODAPY_USERNAME` y `SODAPY_PASSWORD` desde `st.secrets` a variables de entorno (`dashboard/app.py:1646-1651`). Ver §7: en local, el botón "Actualizar ahora" necesita las variables exportadas en el shell o `.streamlit/secrets.toml`.
- `.streamlit/secrets.toml` **no existe** en este equipo (está en `.gitignore`). Lo que hay en `.streamlit/` es solo `config.toml` (tema).
- El `.env` local de esta máquina define `SODAPY_USERNAME` y `SODAPY_PASSWORD` (valores no copiados aquí); no define `SODAPY_APP_TOKEN`.

Ejemplo de `.env` (valores ficticios):

```env
# Opción recomendada
SODAPY_APP_TOKEN=cambia-esto

# O, en su lugar, usuario y contraseña de Socrata
# SODAPY_USERNAME=usuario_ejemplo
# SODAPY_PASSWORD=cambia-esto
```

Ejemplo equivalente para `.streamlit/secrets.toml` (formato clave = valor, según lo que lee `dashboard/app.py`):

```toml
SODAPY_APP_TOKEN = "cambia-esto"
```

## 6. Puesta en marcha

Proyecto **git** con dos remotos (ver Preguntas abiertas). Al verificar (2026-12-04), `origin` coincide con la `master` local (`4dc7425`), pero `deploy/master` está en `ad74d71` y **no comparte historia** con ella (no hay ancestro común: el historial se reescribió):

```text
deploy  https://github.com/b41r0nn/CentineLA.git
origin  https://github.com/B41r0n/CentineLA.git
```

Rama principal: `master`.

1. **Prerrequisitos:** Python 3.12 o superior, git, acceso a internet (API Socrata) y un app token de datos.gov.co (gratis en `dev.socrata.com`, según la documentación).
2. **Obtener el código:**
   ```bash
   git clone https://github.com/B41r0n/CentineLA.git
   cd CentineLA
   ```
   El clon trae `proxy_q_la_honda.csv`, `dataset_6h.csv`, `log_gateway_simulado.csv` y `clf_6h.joblib`, así que **el dashboard arranca sin correr el pipeline**.
3. **Entorno virtual** (Windows PowerShell, según README §8.1):
   ```powershell
   python -m venv venv
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   & venv\Scripts\Activate.ps1
   ```
   En Linux/macOS: `python -m venv venv && source venv/bin/activate` (no está en el README, es el equivalente estándar).
4. **Dependencias:**
   ```bash
   pip install -r requirements.txt
   pip install -r requirements-dev.txt   # solo para pruebas y lint
   ```
5. **Variables:** `cp .env.example .env` (PowerShell: `Copy-Item .env.example .env`) y completar `SODAPY_APP_TOKEN` (o usuario y contraseña). Para que el botón **Actualizar ahora** funcione en local, ver §7.
6. **Arrancar el dashboard:**
   ```bash
   streamlit run dashboard/app.py
   ```
   Puerto: `.streamlit/config.toml` solo define el tema (no hay sección `[server]`), por lo que se aplica el predeterminado de Streamlit, 8501 (no documentado en el README).
7. **(Opcional) Regenerar todo el pipeline desde cero** (README §8.2):
   ```bash
   python scripts/01_buscar_estaciones.py
   python scripts/02_pull_historico.py 0027015290 0027015310 0027015330
   python simulate/04_scs_cn_proxy.py
   python simulate/05_validar_proxy_eventos.py
   python simulate/06_etl_features.py
   python simulate/07_entrenar_modelo_6h.py
   python simulate/08_clasificador_6h.py
   python simulate/09_gateway_simulado.py
   python simulate/10_metricas_ternario.py
   ```
   Cuidado: reentrenar con `08` **no reproduce** el `clf_6h.joblib` actual; si se reentrena hay que correr `09` y `10` y actualizar las cifras fijas del dashboard (`RECALL_*`, `PRECISION_*`) y de la documentación.
8. **Verificar que funciona:**
   ```bash
   python -m pytest -q tests
   python dashboard/_check_fixes.py     # debe terminar con "TODOS LOS CHECKS PASAN"
   python -m ruff check .
   ```
   Y abrir el dashboard (por defecto `http://localhost:8501`) comprobando que muestra "Datos al ..." en el encabezado.

Base de datos y superusuario: no aplica (sin BD servidor, sin autenticación de usuarios).

## 7. Problemas conocidos y solución

| Síntoma | Causa probable | Solución |
| --- | --- | --- |
| "Falta SODAPY_APP_TOKEN en los secrets" al pulsar Actualizar ahora | No hay token ni usuario+contraseña en el entorno. El dashboard solo lee `st.secrets`, no `.env` (no llama a `load_dotenv()`) | Crear `.streamlit/secrets.toml` con `SODAPY_APP_TOKEN`, o exportar la variable en el shell antes de `streamlit run`. En Streamlit Cloud, cargarla en los secrets de la app |
| `ValueError: Se requiere SODAPY_APP_TOKEN, o bien SODAPY_USERNAME y SODAPY_PASSWORD` al correr `02_pull_historico.py` | Falta `.env` | `cp .env.example .env` y completarlo |
| Actualizar ahora muestra un mensaje corto de error y el botón queda en pausa 60 s | Falló algún paso (04, 06, 09, límite de 120 s por paso, o validación batch vs streaming). Se muestran mensajes sin trazas a propósito | Correr los scripts a mano para ver la traza. Los datos anteriores se conservan |
| `09_gateway_simulado.py` termina con código 1 y no escribe el log | La validación streaming vs batch encontró diferencias > 1e-6 | Revisar que `06` y `09` calculen las mismas 18 features; no ignorar el error |
| Tras "dormirse" la app en Streamlit Cloud vuelve a datos viejos | Plan gratuito sin disco persistente | Pulsar Actualizar ahora. El tablero no alerta por sí solo que los datos están atrasados |
| Días en gris en el calendario de 90 días | Menos de 2 estaciones reportando ese día (no significa "sin riesgo"). Al 2026-10-12 hay 22 días grises (25-jul a 20-ago-2026) | Es un comportamiento esperado |
| Cifras del dashboard no coinciden con las de `08` | `08` y `10` evalúan ventanas y modelos distintos; reentrenar cambia el modelo | Reproducir las cifras vigentes con `python simulate/10_metricas_ternario.py` (evalúa el modelo guardado) |
| El CSV local de Olaya Herrera pierde lecturas del sensor 240 | Bug corregido en el commit `b10cd19` (deduplicación solo por estación+hora) | Con el código actual, deduplica por estación+sensor+timestamp. El 13-oct-2026 se volvió a descargar completo el histórico |
| PRECAUCIÓN/ALERTA con 0 mm de lluvia en 24 h | El modelo se apoya en `hora_dia` y `mes` | La regla de lluvia seca (`reglas_alerta.py`) lo anula; si se reentrena, reevaluar si sigue haciendo falta |
| `Set-ExecutionPolicy` bloquea activar el venv en Windows | Política de ejecución de PowerShell | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` (README §8.1) |

## 8. Comandos útiles

| Tarea | Comando |
| --- | --- |
| Dashboard | `streamlit run dashboard/app.py` |
| Pruebas | `python -m pytest -q tests` |
| Verificación del dashboard y simulador | `python dashboard/_check_fixes.py` |
| Lint | `python -m ruff check .` |
| Métricas vigentes del sistema | `python simulate/10_metricas_ternario.py` |
| Variabilidad de lluvia entre estaciones | `python simulate/12_variabilidad_lluvia.py` |
| Actualizar datos (sin dashboard) | función `actualizar_ahora()` de `simulate/11_actualizar_ahora.py` (corre 04, 06 y 09, regenera `centinela.db`) |
| Consultar la copia SQLite | `sqlite3 data/processed/centinela.db "select count(*) from lecturas;"` (requiere el cliente `sqlite3`; no está en el README) |

- **Despliegue:** README indica Streamlit Cloud, con secrets cargados en la app. Procedimiento paso a paso: no documentado.
- **Logs:** no hay logging a archivo; los scripts imprimen en consola y `.gitignore` ignora `*.log`.
- **Respaldos:** no documentados.

## 9. Pendientes y deuda técnica

- **Fechas oficiales de eventos** (`EVENTOS_CONOCIDOS = {}` en `simulate/05_validar_proxy_eventos.py`): sin ellas, la validación del proxy es solo visual. Pendiente crítico en `CENTINELA_CONTEXTO_TECNICO.md` (roadmap 7): derecho de petición formal a `atencionusuario@metropol.gov.co`; solo hubo aviso informal a SIATA.
- **Capa física no implementada** (LoRa, sensores, cámaras, gateway real); diseño de integración (Fase 3) en README §10, marcado "diseño propuesto, no implementado". Archivos nuevos previstos: `gateway/ingesta_lora.py`, `simulate/13_modelo_campo.py`.
- **CN = 81.1 es un supuesto** (reparto de área 40/30/30 y CN por tramo 70/92/85, sin fuente oficial); tipo de suelo HSG C sin confirmar (`simulate/cuenca_la_honda_params.py`).
- **Proxy regional:** las estaciones están a 5.7-6.7 km de la cuenca; las métricas se miden contra el proxy, no contra crecientes observadas.
- **Recall aislado del clasificador no supera ~0.82**; el diseño asume fusión multi-sensor.
- **Modelo sin calibrar en horas secas:** depende de la regla de lluvia seca; evaluar quitar `hora_dia`/`mes` al reentrenar (README §9, punto 11).
- **Datos atrasados sin aviso** en el tablero (README §9, punto 13).
- **Prototipo IoT (sketch Wokwi):** no versionado aquí; issues pendientes listados en `CENTINELA_CONTEXTO_TECNICO.md` (WiFiMulti, umbral de temperatura 28 °C, token Ubidots placeholder, config sin EEPROM).
- **Cifras duplicadas a mano** (constantes `RECALL_*`/`PRECISION_*` en `dashboard/app.py`, README, contexto técnico): hay que actualizarlas a la vez tras cualquier reentrenamiento.
- **Credenciales históricas:** el contexto técnico indica que el historial git se reescribió para quitar credenciales y que las expuestas deben considerarse comprometidas y rotarse. No se puede confirmar desde el repo que se hayan rotado.
- **`.devcontainer/` vacío**; sin Dockerfile, sin CI, sin `.github/`.
- **Archivo suelto:** `simulate/models/clf_6h_baseline_20260913.joblib` (~43 MB) existe en este equipo aunque el commit `c5fc5a2` dice haber quitado el modelo baseline (está en `.gitignore`).
- **Pendiente final de entrega** (documento de 5 pp + video), según el roadmap del contexto técnico.
- No hay marcas `TODO`/`FIXME` en el código Python (la búsqueda solo devolvió usos de la palabra "temporal" en un sentido distinto).

## Preguntas abiertas

- **Responsable en REDIHOS:** ¿quién mantiene este proyecto dentro de REDIHOS y con qué fin? El README lo presenta como proyecto académico individual (ITM).
- **Dos remotos:** `origin` (`B41r0n/CentineLA`) y `deploy` (`b41r0nn/CentineLA`) tienen usuarios con grafía distinta y ambos tienen `master`. Verificado con `git remote update`: `origin/master` = `master` local (`4dc7425`); `deploy/master` = `ad74d71` y **no está sincronizado**: sin ancestro común con la local (historial reescrito) y con commits posteriores (p. ej. "ancho del medidor del simulador", "devuelve la nota de las cifras de la cédula"). ¿Cuál es el remoto oficial y cuál alimenta el despliegue? Sin respuesta.
- **URL y cuenta de Streamlit Cloud:** no documentadas.
- **Si el despliegue corre en `192.168.1.250`** o solo en Streamlit Cloud: no documentado.
- **Puerto local del dashboard:** confirmado que no se fija en el proyecto (`.streamlit/config.toml` sin `[server]`); aplica el predeterminado de Streamlit, 8501.
- **Versión de Python en uso:** el README dice que se prueba con 3.14, pero `requirements.txt` solo exige 3.12+ y esta máquina tiene 3.12.10. No se probó la instalación en limpio.
- **Rotación de credenciales Socrata** tras la reescritura del historial: sin confirmar. Además, el `.env` local usa usuario+contraseña, no app token.
- **Qué hacer con `.devcontainer/` y `.vscode/`** (vacíos).
- **Estado real de pruebas:** `python -m pytest --collect-only -q` con el `.venv` del proyecto recoge **17 tests** (3 archivos en `tests/`). No se ejecutaron `pytest`, `ruff` ni `_check_fixes.py`; que la suite esté verde no está verificado.
