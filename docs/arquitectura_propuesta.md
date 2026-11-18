# Trabajo 2 · Estimación de la frecuencia respiratoria mediante vídeo

**Propuesta de arquitectura** · Entornos Inteligentes (AAL) · Grupo de prácticas 2

---

## 1. En qué consiste la tarea

Estimar la **frecuencia respiratoria** (rpm) de una persona situada frente a un *espejo inteligente* a partir
de vídeo RGB, sin contacto, y mostrar su **evolución temporal y sus limitaciones** como apoyo al autocuidado
(ejercicios voluntarios de respiración). No es un diagnóstico: el servicio reporta tendencia e incertidumbre.

**Idea técnica.** La respiración produce un micro-desplazamiento periódico del tórax/hombros. Si se sigue una
ROI estable en esa zona y se extrae una señal 1-D de su movimiento, la respiración aparece como una componente
dominante en la banda **0,1–0,5 Hz** (6–30 rpm), recuperable por filtrado paso-banda + FFT.

**Condiciones a evaluar** (exigidas por el enunciado): reposo · hablando · movimiento ligero.

**Retos clave:** artefactos de movimiento, habla durante la medida, ropa e iluminación, y fiabilidad de la señal.

**Datos.** COHFACE (vídeo facial + señal de respiración de referencia). Alternativa / baseline de señal:
BIDMC PPG & Respiration (PhysioNet), útil para validar el estimador de frecuencia aislado del problema de visión.

**Métricas.** MAE y RMSE en rpm por escenario, correlación y Bland-Altman, más % de ventanas descartadas por
baja calidad. Comparación frente a un **método base** (p. ej. intensidad media de la ROI sin seguimiento).

---

## 2. Bloques de la arquitectura

```
 ┌──────────┐   ┌─────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌───────────┐
 │ B1       │   │ B2          │   │ B3           │   │ B4           │   │ B5           │   │ B6        │
 │ Ingesta  │──>│ ROI +       │──>│ Señal de     │──>│ Preprocesado │──>│ Estimación   │──>│ Panel /   │
 │ de vídeo │   │ seguimiento │   │ movimiento   │   │ de señal     │   │ + calidad    │   │ demo      │
 └──────────┘   └─────────────┘   └──────────────┘   └──────────────┘   └──────────────┘   └───────────┘
                                                                              │
                                                                              v
                                                                      ┌──────────────┐
                                                                      │ B7 Evaluación│
                                                                      │ vs. referencia│
                                                                      └──────────────┘
```

> **Edge / privacidad por diseño:** se trabaja con la señal derivada, no se almacena el vídeo ni la imagen del
> rostro. Todo el procesado puede ejecutarse localmente.

### B1 · Ingesta de vídeo
Lectura de los vídeos del dataset (y opcionalmente webcam para la demo), con remuestreo a FPS fijo y
alineación temporal con la señal de respiración de referencia. Salida: secuencia de frames + `fs` conocido.

### B2 · Detección de ROI y seguimiento
Landmarks con **MediaPipe Pose/FaceMesh** para localizar hombros y parte alta del tórax, y definir una ROI
estable frame a frame. Compensa la deriva de la cabeza y hace el método invariante a la posición del usuario.
Salida: coordenadas de ROI por frame + indicador de validez.

### B3 · Extracción de la señal de movimiento
Conversión de la ROI en una señal 1-D por frame. Dos vías comparables:
- **Desplazamiento / flujo óptico** vertical medio de la ROI (robusto, interpretable).
- **Magnificación de movimiento** o variación de intensidad media de la ROI (estilo rPPG) como alternativa.

Salida: serie temporal cruda `s(t)`.

### B4 · Preprocesado de señal
`detrend` + interpolación de huecos + normalización, **filtro paso-banda 0,1–0,5 Hz** (Butterworth) y
**ventaneo deslizante** (p. ej. 30 s con 50 % de solape). El tamaño de ventana fija el compromiso
latencia ↔ estabilidad.

### B5 · Estimación de frecuencia + calidad de señal
Por ventana: **FFT** → frecuencia dominante en banda (con detección de picos como contraste) → rpm.
En paralelo, un **indicador de calidad** (SNR en banda, energía fuera de banda, validez de la ROI, magnitud de
movimiento global) decide si la medida es fiable. Si no lo es, el sistema **se abstiene** en lugar de estimar.

### B6 · Panel / demo del servicio
Vista mínima de espejo inteligente: rpm actual, curva de evolución, ventanas marcadas como *poco fiables* y una
acción voluntaria (iniciar ejercicio de respiración guiada). Es la ilustración de la **integración en el entorno
inteligente** y de la **gestión de la incertidumbre** que pide el póster.

### B7 · Evaluación experimental
Comparación de las rpm estimadas contra la banda respiratoria de referencia del dataset: MAE/RMSE **por
escenario** (reposo / habla / movimiento), partición **por sujeto** (ningún sujeto en train y test a la vez),
tabla frente al método base y análisis de los tramos descartados.

---

## 3. Entorno / repositorio propuesto

Práctica de 25–30 h: repositorio **mínimo**, reproducible y sin infraestructura accesoria.

```
EI_breathing_estimation/
├── README.md              # qué es, cómo instalar, cómo reproducir, origen de los datos
├── requirements.txt       # opencv, mediapipe, numpy, scipy, pandas, matplotlib, scikit-learn, streamlit
├── config.yaml            # rutas, fs, banda 0.1-0.5 Hz, ventana/solape, umbrales de calidad
├── data/                  # NO versionado (.gitignore): dataset descargado por el usuario
├── results/               # NO versionado: métricas y figuras generadas
├── docs/                  # enunciados, esta propuesta y el póster final
└── src/
    ├── signal_extraction.py   # B1 + B2 + B3: vídeo -> señal cruda (.csv por vídeo)
    ├── estimate.py            # B4 + B5: señal -> rpm por ventana + flag de calidad
    ├── evaluate.py            # B7: métricas por escenario + figuras del póster
    └── app.py                 # B6: panel Streamlit (fichero o webcam)
```

**Decisiones de diseño del repo**
- **4 módulos y un script de configuración**: cada bloque de la arquitectura tiene un único sitio donde vive.
- **Dos etapas desacopladas por CSV**: extraer la señal (lento, una vez) y estimar/evaluar (rápido, iterativo).
  Permite ajustar filtros y ventanas sin reprocesar el vídeo.
- **Sin notebooks como código fuente**: las figuras salen de `evaluate.py` para que los resultados sean
  reproducibles con un comando.
- **Datasets fuera del repo**: solo instrucciones de descarga, por licencia.

**Flujo de reproducción**

```bash
pip install -r requirements.txt
python -m src.signal_extraction      # vídeo -> results/signals/*.csv
python -m src.estimate               # señal -> results/rpm/*.csv
python -m src.evaluate               # métricas + figuras -> results/
streamlit run src/app.py             # demo del servicio
```

---

## 4. Alcance y plan mínimo

| Fase | Objetivo | Resultado |
|---|---|---|
| 1 | Dataset descargado y señal de referencia leída y alineada | `signal_extraction.py` sobre 2–3 vídeos |
| 2 | Pipeline B1–B5 completo con parámetros de `config.yaml` | rpm por ventana en un vídeo |
| 3 | Evaluación por escenario + método base | tabla MAE/RMSE |
| 4 | Métrica de calidad y regla de abstención | % descartes y su efecto en el MAE |
| 5 | Panel de demo y póster | `app.py` + PDF A2 |

**Riesgo principal:** que la señal no sea recuperable en el escenario *hablando*. Mitigación prevista: ese caso
se reporta como limitación medida (no como fallo) y es precisamente lo que activa la regla de abstención.
