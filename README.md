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
| **B1** Ingesta | Lee el vídeo a FPS fijo y carga la señal de respiración de referencia, alineada en el tiempo. | `src/signal_extraction.py` |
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

## Estructura

```
├── config.yaml            # todos los parámetros del pipeline (contrato entre módulos)
├── requirements.txt
├── data/                  # dataset descargado por el usuario · NO versionado
├── results/               # señales, rpm y figuras generadas · NO versionado
├── docs/                  # enunciados, propuesta de arquitectura y póster
└── src/
    ├── __init__.py            # carga de configuración
    ├── signal_extraction.py   # B1 · B2 · B3
    ├── estimate.py            # B4 · B5
    ├── evaluate.py            # B7
    └── app.py                 # B6
```

## Datos

**COHFACE** — vídeo facial sincronizado con señal de respiración de referencia.
Descarga previa solicitud en <https://www.idiap.ch/dataset/cohface> y descomprimir en `data/cohface/`.

Alternativa para validar el estimador de frecuencia aislado del problema de visión:
**BIDMC PPG & Respiration** (PhysioNet), <https://physionet.org/content/bidmc/>.

> Los datasets **no se redistribuyen** en este repositorio por sus condiciones de licencia.

## Instalación y uso

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.signal_extraction    # B1-B3 · vídeo -> results/signals/*.csv
python -m src.estimate             # B4-B5 · señal -> results/rpm/*.csv
python -m src.evaluate             # B7    · métricas y figuras -> results/
streamlit run src/app.py           # B6    · demo del servicio
```

Los parámetros (banda, ventana, umbrales de calidad, rutas) se cambian en `config.yaml`, nunca en el código.

## Evaluación

- **Escenarios:** reposo · hablando · movimiento ligero.
- **Métricas:** MAE y RMSE en rpm por escenario, sesgo, correlación y Bland-Altman.
- **Método base:** intensidad media de la ROI sin seguimiento.
- **Partición por sujeto:** ningún sujeto aparece a la vez en ajuste y prueba.
- **Abstención:** se reporta el % de ventanas descartadas y el MAE con y sin descarte.
