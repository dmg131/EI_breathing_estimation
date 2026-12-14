# Estimación de la frecuencia respiratoria mediante vídeo

**Trabajo 2** · Entornos Inteligentes (AAL) · Grupo de prácticas 2

Servicio para un *espejo inteligente* que estima la frecuencia respiratoria (rpm) de una persona a partir de
vídeo RGB, sin contacto, y muestra su evolución junto a sus limitaciones. Es un apoyo al autocuidado y a los
ejercicios voluntarios de respiración: **no es un diagnóstico**.

**Idea técnica.** La respiración produce un micro-desplazamiento periódico del tórax y los hombros. Siguiendo
una ROI en esa zona y extrayendo una señal 1-D de su movimiento, la respiración aparece como componente
dominante en la banda **0,1–0,5 Hz** (6–30 rpm), recuperable con filtrado paso-banda + FFT.

Propuesta de arquitectura detallada: [docs/arquitectura_propuesta.md](docs/arquitectura_propuesta.md).

---

## Bloques

```
 ┌──────────┐   ┌─────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌───────────┐
 │ B1       │   │ B2          │   │ B3           │   │ B4           │   │ B5           │   │ B6        │
 │ Ingesta  │──>│ ROI +       │──>│ Señal de     │──>│ Preprocesado │──>│ Estimación   │──>│ Panel /   │
 │ de vídeo │   │ seguimiento │   │ movimiento   │   │ de señal     │   │ + calidad    │   │ demo      │
 └──────────┘   └─────────────┘   └──────────────┘   └──────────────┘   └──────────────┘   └───────────┘
                                                                              │
                                                                              v
                                                                      ┌───────────────┐
                                                                      │ B7 Evaluación │
                                                                      └───────────────┘
```

| Bloque | Qué hace | Dónde |
|---|---|---|
| **B1** Ingesta | Lee el vídeo a FPS fijo (con reescalado para acotar memoria) y carga la referencia respiratoria alineada en el tiempo. | `src/signal_extraction.py` |
| **B2** ROI + seguimiento | Localiza hombros/tórax con MediaPipe Pose y mantiene una ROI estable frame a frame, invariante a la posición del usuario. | `src/signal_extraction.py` |
| **B3** Señal de movimiento | Convierte la ROI en una serie temporal 1-D (flujo óptico vertical o intensidad media). | `src/signal_extraction.py` |
| **B4** Preprocesado | Detrend, filtro Butterworth 0,1–0,5 Hz y ventaneo deslizante (30 s, 50 % de solape). | `src/estimate.py` |
| **B5** Estimación + calidad | FFT → frecuencia dominante → rpm, más un indicador de fiabilidad (SNR en banda, validez de ROI, movimiento global) que permite **abstenerse**. | `src/estimate.py` |
| **B6** Panel / demo | Vista de espejo: rpm actual, evolución, aviso de medida poco fiable y ejercicio de respiración opcional. | `src/app.py` |
| **B7** Evaluación | MAE/RMSE por escenario, comparación con el método base y efecto de la abstención. Figuras del póster. | `src/evaluate.py` |

El pipeline está partido en **dos etapas desacopladas por CSV**: extraer la señal es lento y se hace una vez;
estimar y evaluar es rápido y se itera sin volver a procesar el vídeo.

```
vídeo  ──B1-B3──>  results/signals/*.csv  ──B4-B5──>  results/rpm/*.csv  ──B7──>  results/
```

### Privacidad por diseño
Todo el procesado es local y se trabaja con la señal derivada: **no se almacena el vídeo ni la imagen del
rostro**, solo la serie temporal del movimiento de la ROI.

---

## Los tres frentes de trabajo y el contrato entre ellos

El pipeline es una cadena (B1→B7), así que repartirlo por bloques sin más dejaría a dos personas
esperando a la tercera. Para poder trabajar **en paralelo** se agrupan los siete bloques en tres
frentes y se fija un **contrato**: el formato exacto de los dos CSV intermedios.

| Frente | Bloques | Entrada | Salida | Se valida con |
|---|---|---|---|---|
| **1 · Visión** | B1 · B2 · B3 | vídeo | `signals/*.csv` | inspección visual de la ROI sobre el vídeo |
| **2 · Señal** | B4 · B5 | `signals/*.csv` | `rpm/*.csv` | señal sintética y BIDMC (respiración real, sin vídeo) |
| **3 · Datos, evaluación y servicio** | B7 · B6 | `rpm/*.csv` + referencia | métricas y panel | referencia del dataset |

Como el contrato está fijado, **nadie espera a nadie**: cada frente desarrolla contra los ficheros de
ejemplo de [`fixtures/`](fixtures/) y no necesita que los otros dos hayan terminado.

### Contrato 1 · señal cruda — `results/signals/<video>.csv`

Una fila por frame. Ejemplo: [`fixtures/signal_example.csv`](fixtures/signal_example.csv).

| Columna | Tipo | Qué es |
|---|---|---|
| `t` | s | Instante del frame desde el inicio, a `target_fps` **constante**. La estimación de frecuencia depende de que este paso sea regular. |
| `s_raw` | px | **La señal.** Desplazamiento vertical medio de la ROI en ese frame, sin filtrar. Es lo que oscila al respirar. Vacío si no hay medida. |
| `roi_valid` | 0/1 | Si el seguimiento localizó los hombros en ese frame. A 0, `s_raw` va vacío. |
| `global_motion` | 0–1 | Movimiento de la escena completa. **No es señal, es metadato**: avisa de que la persona se ha movido o girado. |

### Contrato 2 · frecuencia estimada — `results/rpm/<video>.csv`

Una fila por ventana de análisis (30 s, 50 % de solape). Ejemplo: [`fixtures/rpm_example.csv`](fixtures/rpm_example.csv).

| Columna | Tipo | Qué es |
|---|---|---|
| `t_centro` | s | Centro temporal de la ventana. Con 30 s y 50 % de solape: 15, 30, 45… |
| `rpm` | rpm | Frecuencia respiratoria estimada: pico dominante de la FFT en 0,1–0,5 Hz, ×60. |
| `snr_db` | dB | Relación señal-ruido del pico frente al resto de la banda. Mide si **hay** un pico claro. |
| `reliable` | 0/1 | Veredicto de la **regla de abstención**. A 0, el panel no muestra el número: muestra «medida poco fiable». |

> **Resolución espectral:** una ventana de 30 s da bines de 1/30 Hz, es decir **2 rpm**. Para bajar de ahí hay
> que interpolar el pico (interpolación parabólica) o alargar la ventana, lo que cuesta latencia.

### Ficheros de ejemplo

`fixtures/` contiene 2 minutos simulados con tres tramos: reposo a 15 rpm, un tramo de movimiento, y reposo
a 20 rpm. Están versionados a propósito (`results/` no lo está) porque **son el contrato**: sirven para
desarrollar B4–B7 sin tener aún nada de visión, y como caso de prueba con resultado conocido.

| Tramo | `t` | Qué simula | Resultado esperado |
|---|---|---|---|
| 1 | 0–60 s | Reposo, 15 rpm, señal limpia | ≈ 15 rpm, `reliable=1` |
| 2 | 60–90 s | La persona se mueve; ROI perdida entre 68 y 74 s | basura, `reliable=0` |
| 3 | 90–120 s | Reposo, 20 rpm | ≈ 20 rpm, `reliable=1` |

Fijaos en la ventana centrada en **75 s**: tiene `snr_db` de 14,7 —alto— y sin embargo `reliable=0`. El
artefacto de movimiento cae **dentro** de la banda respiratoria y se disfraza de respiración con un pico
perfectamente nítido, a 9,97 rpm. Un criterio basado solo en SNR la habría aceptado. Por eso
`is_reliable()` cruza tres indicadores: SNR, `roi_valid` y `global_motion`.

---

## Estructura

```
├── config.yaml            # todos los parámetros del pipeline (contrato entre módulos)
├── download_dataset.py    # descarga automática de MPSC-RR (por defecto solo vista 'front')
├── requirements.txt
├── data/                  # dataset descargado por el usuario · NO versionado
│   ├── mpsc-rr/           #   vídeos MPSC-RR + metadata.json
│   └── annotations/       #   ground truth: timestamps de respiración (SÍ versionado)
├── results/               # señales, rpm y figuras generadas · NO versionado
├── fixtures/              # CSV de ejemplo: el contrato entre frentes · SÍ versionado
├── docs/                  # enunciados, propuesta de arquitectura y póster
└── src/
    ├── __init__.py            # carga de configuración
    ├── signal_extraction.py   # B1 · B2 · B3
    ├── estimate.py            # B4 · B5
    ├── evaluate.py            # B7
    └── app.py                 # B6
```

## Datos

**MPSC-RR** — vídeo RGB para estimación de frecuencia respiratoria sin contacto
(<https://huggingface.co/datasets/justchugh/MPSC-RR>, licencia CC BY 4.0).

El dataset incluye varias vistas (*front*, *back*, *side*, *lying*). Como el servicio simula un
**espejo**, solo usamos la vista **frontal** (`front`); el resto se descarta. Qué vistas se procesan se
controla en `config.yaml` → `dataset.include_views` (por defecto `[front]`).

### Descarga automática (solo vista `front`)

Para no descargar el dataset completo (~5,5 GB), el repositorio incluye [`download_dataset.py`](download_dataset.py),
que usa únicamente la librería estándar de Python y descarga por defecto **solo los vídeos de la vista `front`**
junto a `metadata.json` en `data/mpsc-rr/`:

```bash
python download_dataset.py              # descarga solo vista 'front' en data/mpsc-rr/
python download_dataset.py /otra/ruta   # opcional: especifica otra carpeta de destino
```

- Es **reanudable**: si la descarga se interrumpe, basta con volver a ejecutarlo y saltará los ficheros ya descargados.
- Si en algún momento se necesitara bajar el dataset completo (las 4 vistas), basta con cambiar `VIEWS = ["front"]` por `VIEWS = []` en `download_dataset.py`.

**Ground truth.** El dataset no trae una señal física de respiración (cinturón). La referencia son
**anotaciones manuales** de los instantes de cada respiración (`breath_id, time_s`), versionadas en
`data/annotations/`. `src/evaluate.py` las convierte a rpm por ventana para comparar con las predicciones.

Alternativa para validar el estimador de frecuencia aislado del problema de visión:
**BIDMC PPG & Respiration** (PhysioNet), <https://physionet.org/content/bidmc/>.

> Los vídeos del dataset **no se redistribuyen** en este repositorio por sus condiciones de licencia.

## Instalación y uso

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python download_dataset.py         # descarga solo la vista 'front' de MPSC-RR en data/mpsc-rr/
python -m src.signal_extraction    # B1-B3 · vídeo (solo vista front) -> results/signals/*.csv
python -m src.estimate             # B4-B5 · señal -> results/rpm/*.csv
python -m src.evaluate             # B7    · métricas y figuras -> results/
streamlit run src/app.py           # B6    · demo del servicio
```

Para evaluar contra las anotaciones de respiración directamente:

```bash
python -m src.evaluate --ref data/annotations/preliminar --rpm results/rpm
```

Los parámetros (banda, ventana, umbrales de calidad, rutas) se cambian en `config.yaml`, nunca en el código.

Para desarrollar sin dataset, apuntad las rutas a los ficheros de ejemplo:

```bash
cp fixtures/signal_example.csv results/signals/
python -m src.estimate      # debe dar ~15 rpm en las 3 primeras ventanas y 20 rpm en la última
```

## Evaluación

- **Escenarios:** reposo · hablando · movimiento ligero.
- **Métricas:** MAE y RMSE en rpm por escenario, sesgo, correlación y Bland-Altman.
- **Método base:** intensidad media de la ROI sin seguimiento.
- **Partición por sujeto:** ningún sujeto aparece a la vez en ajuste y prueba.
- **Abstención:** se reporta el % de ventanas descartadas y el MAE con y sin descarte.
