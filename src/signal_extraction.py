"""
B1-B3 · Vídeo -> señal respiratoria cruda.

B1 Ingesta: lee el vídeo a FPS fijo y carga la señal de referencia del dataset.
B2 ROI + seguimiento: localiza hombros/tórax con MediaPipe y define una ROI estable.
B3 Señal de movimiento: convierte la ROI en una serie temporal 1-D.

Salida: un CSV por vídeo en results/signals/ con columnas
        [t, s_raw, roi_valid, global_motion]
"""

from . import ROOT, load_config

from pathlib import Path

import cv2
import numpy as np
import h5py
import pandas as pd
import mediapipe as mp

# Candidatos para el dataset de respiracion dentro del HDF5, por orden de preferencia.
# COHFACE guarda tambien el pulso (BVP) en el mismo fichero: el filtro de _BAD_KEYS
# evita cogerlo por error, porque daria ~60-80 bpm y caeria fuera de la banda.
_RESP_KEYS = ("respiration", "resp", "breathing", "breath")
_TIME_KEYS = ("time", "timestamps", "t")
_BAD_KEYS = ("pulse", "bvp", "ppg", "ecg", "hr")
_FS_ATTRS = ("sample_rate", "sampling_rate", "samplerate", "fs", "rate", "frequency")

# Parametros de Farneback (flujo optico denso). Se quedan aqui, y no en config.yaml,
# porque son detalle de implementacion del metodo y no parametros del experimento.
# Si en algun momento hay que tunearlos, su sitio es config.yaml bajo signal.flow.
_FLOW_PARAMS = dict(pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0)

# Resolucion a la que se reduce cada frame para medir el movimiento global.
_MOTION_SIZE = (64, 64)

_VIDEO_EXTS = (".avi", ".mp4", ".mkv", ".mov")


# --- Funciones auxiliares ---------------------------------------------------
def _flatten(h5file) -> dict:
    """{nombre en minusculas -> ruta real} de todos los datasets, incluidos los anidados."""
    found = {}
    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            found[name.split("/")[-1].lower()] = name

    h5file.visititems(visit)
    return found


def _pick(datasets: dict, candidates, exclude=frozenset()) -> str | None:
    """
    Ruta del dataset que case con los candidatos, descartando otras señales
    fisiologicas y las rutas de 'exclude'.

    Primero coincidencia EXACTA de nombre y solo despues parcial, porque si no
    un candidato corto casa donde no debe: 't' es subcadena de 'respiration'.
    La parcial se limita a candidatos de 4+ caracteres por el mismo motivo.
    """
    def usable(name, path):
        return path not in exclude and not any(bad in name for bad in _BAD_KEYS)

    for cand in candidates:                      # 1. nombre exacto
        for name, path in datasets.items():
            if name == cand and usable(name, path):
                return path

    for cand in candidates:                      # 2. subcadena, solo si es discriminante
        if len(cand) < 4:
            continue
        for name, path in datasets.items():
            if cand in name and usable(name, path):
                return path
    return None


def _derive_fs(h5file, datasets, resp_path, n, cfg) -> float:
    """fs en Hz. Se deriva del fichero; cfg solo es el ultimo recurso."""
    # 1. Vector de tiempos explicito: la fuente mas fiable.
    time_path = _pick(datasets, _TIME_KEYS, exclude={resp_path})
    if time_path is not None:
        t = np.asarray(h5file[time_path], dtype=np.float64).ravel()
        if t.size > 1:
            dt = np.median(np.diff(t))
            if dt > 0:
                return float(1.0 / dt)

    # 2. Atributo del propio dataset o de la raiz.
    for holder in (h5file[resp_path], h5file):
        for key in _FS_ATTRS:
            for attr, val in holder.attrs.items():
                if attr.lower() == key:
                    fs = float(np.asarray(val).ravel()[0])
                    if fs > 0:
                        return fs

    # 3. Fallback declarado en config.yaml (reference.fs). Nunca un numero en el codigo.
    fs_cfg = ((cfg or {}).get("reference") or {}).get("fs")
    if fs_cfg:
        return float(fs_cfg)

    raise ValueError(
        f"No se pudo derivar fs de '{resp_path}' ({n} muestras): el fichero no trae "
        "vector de tiempos ni atributo de frecuencia. Fija 'reference.fs' en config.yaml "
        "o calculala como n_muestras / duracion_del_video."
    )

# --- B1 ---------------------------------------------------------------------

def read_video(path: str, target_fps: float) -> np.ndarray:
    """Devuelve los frames del vídeo remuestreados a target_fps (en formato RGB)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el video en: {path}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if orig_fps <= 0 or total_frames <= 0:
        cap.release()
        raise ValueError("Metadatos de FPS o número de frames inválidos.")

    # Calcular índices de frames a conservar
    duration = total_frames / orig_fps
    num_target_frames = int(np.floor(duration * target_fps))
    
    # Instantes temporales ideales y su correspondencia en índices del vídeo original
    target_times = np.arange(num_target_frames) / target_fps
    target_indices = np.round(target_times * orig_fps).astype(int)
    
    # Asegurar rango válido
    target_indices = np.clip(target_indices, 0, total_frames - 1)

    # Lectura secuencial eficiente
    frames = []
    current_idx = 0
    target_ptr = 0

    while target_ptr < len(target_indices):
        ret, frame = cap.read()
        if not ret:
            break

        # Si el frame actual corresponde a uno (o varios, si upsampleamos) de los objetivos
        while target_ptr < len(target_indices) and current_idx == target_indices[target_ptr]:
            # Convertimos de BGR (OpenCV) a RGB (estándar en visión/MediaPipe/PyTorch)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            target_ptr += 1

        current_idx += 1

    cap.release()
    return np.array(frames)

def read_reference(path, cfg=None) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Carga la senal de respiracion de referencia de COHFACE (.hdf5).

    Devuelve (t, x, fs):
      t  -> instantes de muestreo en s, empezando en 0
      x  -> onda cruda de la banda respiratoria, sin filtrar ni normalizar
      fs -> frecuencia de muestreo en Hz, derivada del fichero

    NO devuelve rpm. La conversion a rpm la hace B7 (reference_rpm) aplicando el
    mismo ventaneo y la misma FFT que B4-B5, para que la comparacion sea limpia.
    """

    with h5py.File(path, "r") as f:
        datasets = _flatten(f)
        if not datasets:
            raise ValueError(f"El HDF5 no contiene ningun dataset: {path}")

        resp_path = _pick(datasets, _RESP_KEYS)
        if resp_path is None:
            raise ValueError(
                f"No se encontro la senal de respiracion en {path}. "
                f"Datasets presentes: {sorted(datasets)}. "
                "Revisa el nombre y anadelo a _RESP_KEYS si el dataset usa otro."
            )

        x = np.asarray(f[resp_path], dtype=np.float64).ravel()
        if x.size < 2:
            raise ValueError(f"La senal '{resp_path}' tiene {x.size} muestras: insuficiente.")

        fs = _derive_fs(f, datasets, resp_path, x.size, cfg)

    # t reconstruido a paso constante: el ventaneo y la FFT lo exigen regular.
    # Se asume que video y referencia arrancan en el mismo instante (COHFACE los graba
    # sincronizados); si algun sujeto no lo estuviera, la correccion va fuera de aqui.
    t = np.arange(x.size, dtype=np.float64) / fs

    n_nan = int(np.count_nonzero(~np.isfinite(x)))
    if n_nan:
        print(f"[read_reference] aviso: {n_nan}/{x.size} muestras no finitas en {resp_path}")

    return t, x, fs


# --- B2 ---------------------------------------------------------------------

_POSE = None


def _get_pose(cfg):
    """
    Instancia de MediaPipe Pose reutilizable.

    Crearla cuesta caro, asi que se cachea. process_video crea la suya y la pasa
    por parametro; esta cache solo sirve para llamar a detect_roi de forma aislada
    (pruebas, inspeccion visual de la ROI sobre un frame concreto).
    """
    global _POSE
    if _POSE is None:
        conf = float(cfg["roi"]["min_detection_confidence"])
        _POSE = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=conf,
            min_tracking_confidence=conf,
        )
    return _POSE


def detect_roi(frame, cfg, pose=None):
    """
    Devuelve el rectángulo de ROI (tórax/hombros) y si la detección es válida.

    Devuelve ((x, y, w, h), valid) en píxeles. La ROI va de hombro a hombro en
    horizontal y baja hacia el tórax una fracción roi.expand_down de la distancia
    entre hombros, de modo que su tamaño escala con la distancia a la cámara.

    valid=False cuando no hay landmarks, cuando la visibilidad de los hombros no
    llega a roi.min_detection_confidence o cuando el rectángulo sale degenerado.
    En ese caso el contrato manda dejar s_raw vacío para ese frame.
    """
    source = cfg["roi"].get("source", "pose")
    if source != "pose":
        raise ValueError(
            f"roi.source='{source}' no implementado: por ahora solo 'pose'. "
            "Para 'face' habría que añadir FaceMesh a B2."
        )

    if pose is None:
        pose = _get_pose(cfg)

    h, w = frame.shape[:2]
    res = pose.process(np.ascontiguousarray(frame))
    if res.pose_landmarks is None:
        return (0, 0, 0, 0), False

    idx_l, idx_r = cfg["roi"]["landmarks"]
    lms = res.pose_landmarks.landmark
    if max(idx_l, idx_r) >= len(lms):
        return (0, 0, 0, 0), False
    a, b = lms[idx_l], lms[idx_r]

    # La visibilidad del landmark es la confianza real de ESTE frame: sin este
    # filtro MediaPipe devuelve hombros "inventados" cuando el torso sale del plano.
    min_conf = float(cfg["roi"]["min_detection_confidence"])
    if min(getattr(a, "visibility", 1.0), getattr(b, "visibility", 1.0)) < min_conf:
        return (0, 0, 0, 0), False

    xa, ya = a.x * w, a.y * h
    xb, yb = b.x * w, b.y * h
    d = float(np.hypot(xa - xb, ya - yb))
    if d <= 1.0:
        return (0, 0, 0, 0), False

    x0 = int(round(min(xa, xb)))
    x1 = int(round(max(xa, xb)))
    y0 = int(round((ya + yb) / 2.0))
    y1 = int(round(y0 + float(cfg["roi"]["expand_down"]) * d))

    x0, x1 = max(0, min(x0, w - 1)), max(0, min(x1, w))
    y0, y1 = max(0, min(y0, h - 1)), max(0, min(y1, h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return (0, 0, 0, 0), False

    return (x0, y0, x1 - x0, y1 - y0), True


def _stable_box(boxes, frame_shape):
    """
    Una única caja para todo el vídeo: la mediana de las detecciones válidas.

    Se fija a propósito en lugar de seguir los hombros frame a frame. Si la caja
    siguiera al tórax, el flujo óptico medido DENTRO del recorte perdería justo el
    micro-desplazamiento que buscamos: la caja y el pecho subirían juntos y el
    movimiento relativo sería casi nulo. Con la caja quieta, el tórax se mueve
    dentro del recorte y la respiración queda en la señal.

    La mediana (y no la media) evita que un par de detecciones malas desplacen la
    caja. El precio es que si el sujeto cambia de postura la caja deja de encajar;
    eso lo delata global_motion y B5 se abstiene de ese tramo.
    """
    arr = np.asarray(boxes, dtype=np.float64)
    cx = float(np.median(arr[:, 0] + arr[:, 2] / 2.0))
    cy = float(np.median(arr[:, 1] + arr[:, 3] / 2.0))
    h, w = frame_shape[:2]

    bw = int(max(2, min(round(float(np.median(arr[:, 2]))), w)))
    bh = int(max(2, min(round(float(np.median(arr[:, 3]))), h)))

    # Se desplaza la caja hacia dentro en vez de recortarla: el flujo óptico exige
    # que todos los recortes tengan el mismo tamaño.
    x = max(0, min(int(round(cx - bw / 2.0)), w - bw))
    y = max(0, min(int(round(cy - bh / 2.0)), h - bh))
    return x, y, bw, bh


# --- B3 ---------------------------------------------------------------------

def roi_to_signal(roi_frames, method):
    """
    ROI por frame -> señal 1-D ('optical_flow' o 'mean_intensity').

    Devuelve un vector de la misma longitud que roi_frames.

    'optical_flow'   desplazamiento vertical acumulado de la ROI, en px. Farneback
                     entre recortes consecutivos da la componente vertical media
                     (una velocidad); el acumulado la convierte en desplazamiento,
                     que es lo que define el contrato. La deriva que introduce ese
                     acumulado es justo lo que quita el detrend de B4.
    'mean_intensity' intensidad media del recorte. Es el método base de comparación
                     (evaluation.baseline). Sus unidades no son px, pero para estimar
                     una FRECUENCIA eso es indiferente.
    """
    n = len(roi_frames)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in roi_frames]

    if method == "mean_intensity":
        return np.array([float(g.mean()) for g in grays], dtype=np.float64)

    if method != "optical_flow":
        raise ValueError(
            f"signal.method='{method}' desconocido: usa 'optical_flow' o 'mean_intensity'."
        )

    dy = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        flow = cv2.calcOpticalFlowFarneback(grays[i - 1], grays[i], None, **_FLOW_PARAMS)
        dy[i] = float(flow[..., 1].mean())      # [..., 1] = componente vertical
    return np.cumsum(dy)


def global_motion(frames):
    """
    Magnitud de movimiento global, para el indicador de calidad (B5).

    Diferencia absoluta media entre frames consecutivos sobre el frame COMPLETO
    reducido a _MOTION_SIZE, normalizada a [0, 1]. Se reduce el frame para que la
    medida no la domine el ruido del sensor píxel a píxel.

    No es señal, es metadato: avisa de que la persona se ha movido o girado y de
    que el tramo no es de fiar aunque la FFT saque un pico limpio.
    """
    n = len(frames)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    small = [
        cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), _MOTION_SIZE,
                   interpolation=cv2.INTER_AREA).astype(np.float32)
        for f in frames
    ]
    m = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        m[i] = float(np.abs(small[i] - small[i - 1]).mean() / 255.0)
    if n > 1:
        m[0] = m[1]                             # el primer frame no tiene anterior
    return m


def process_video(video_path, cfg):
    """
    Encadena B1-B3 sobre un vídeo y devuelve el DataFrame de la señal.

    Columnas [t, s_raw, roi_valid, global_motion], una fila por frame, según el
    contrato del README. t va a paso constante target_fps: de ello depende que la
    estimación de frecuencia de B4-B5 tenga sentido.
    """
    fps = float(cfg["video"]["target_fps"])
    frames = read_video(str(video_path), fps)
    if len(frames) == 0:
        raise ValueError(f"El vídeo no devolvió ningún frame: {video_path}")

    max_s = cfg["video"].get("max_seconds")
    if max_s:
        frames = frames[: int(round(float(max_s) * fps))]
    n = len(frames)

    # B2: se detecta en todos los frames (para roi_valid) y se fija una sola caja.
    conf = float(cfg["roi"]["min_detection_confidence"])
    with mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=conf,
        min_tracking_confidence=conf,
    ) as pose:
        dets = [detect_roi(frames[i], cfg, pose=pose) for i in range(n)]

    roi_valid = np.array([1 if v else 0 for _, v in dets], dtype=np.int8)
    valid_boxes = [b for b, v in dets if v]
    gm = global_motion(frames)
    t = np.arange(n, dtype=np.float64) / fps

    if not valid_boxes:
        # Nunca se localizaron los hombros. Se devuelve el CSV completo con s_raw
        # vacío en vez de reventar: así B5 se abstiene y B7 lo cuenta como descarte,
        # que es información, mientras que una excepción aquí solo perdería el vídeo.
        print(f"[process_video] aviso: ROI nunca válida en {video_path}")
        return pd.DataFrame({
            "t": t,
            "s_raw": np.full(n, np.nan),
            "roi_valid": roi_valid,
            "global_motion": gm,
        })

    x, y, bw, bh = _stable_box(valid_boxes, frames[0].shape)
    roi_frames = frames[:, y:y + bh, x:x + bw]

    s = np.asarray(roi_to_signal(roi_frames, cfg["signal"]["method"]), dtype=np.float64)
    s[roi_valid == 0] = np.nan                  # contrato: s_raw vacío si no hay ROI

    return pd.DataFrame({
        "t": t,
        "s_raw": s,
        "roi_valid": roi_valid,
        "global_motion": gm,
    })


def main():
    cfg = load_config()
    dataset = ROOT / cfg["paths"]["dataset"]
    out_dir = ROOT / cfg["paths"]["signals"]
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(p for p in dataset.rglob("*") if p.suffix.lower() in _VIDEO_EXTS)
    if not videos:
        raise SystemExit(
            f"No se encontró ningún vídeo en {dataset} "
            f"(extensiones buscadas: {', '.join(_VIDEO_EXTS)}). "
            "Descarga el dataset y revisa paths.dataset en config.yaml."
        )

    errors = []
    for i, v in enumerate(videos, 1):
        # COHFACE llama data.avi a todos los vídeos, así que el nombre de salida se
        # construye con la ruta relativa (sujeto_sesion) para que sea único.
        name = "_".join(v.relative_to(dataset).with_suffix("").parts)
        out = out_dir / f"{name}.csv"
        print(f"[{i}/{len(videos)}] {v.relative_to(dataset)} -> {out.name}", flush=True)
        try:
            df = process_video(v, cfg)
            df.to_csv(out, index=False)          # NaN -> campo vacío, según contrato
            print(f"    {len(df)} frames · ROI válida {df['roi_valid'].mean():.1%}", flush=True)
        except Exception as e:                   # un vídeo corrupto no corta la tanda
            errors.append((v, e))
            print(f"    ERROR: {type(e).__name__}: {e}", flush=True)

    print(f"\n{len(videos) - len(errors)}/{len(videos)} vídeos procesados -> {out_dir}")
    for v, e in errors:
        print(f"  con error: {v.relative_to(dataset)}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
