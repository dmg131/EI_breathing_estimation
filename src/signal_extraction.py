"""
B1-B3 · Vídeo -> señal respiratoria cruda.

B1 Ingesta: lee el vídeo a FPS fijo y carga la señal de referencia del dataset.
B2 ROI + seguimiento: localiza hombros/tórax con MediaPipe y define una ROI estable.
B3 Señal de movimiento: convierte la ROI en una serie temporal 1-D.

Salida: un CSV por vídeo en results/signals/ con columnas
        [t, s_raw, roi_valid, global_motion]
"""

from . import ROOT, load_config

import json
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlretrieve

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

# Modelo oficial de MediaPipe Tasks para versiones de mediapipe sin mp.solutions.
# Se guarda dentro de data/ (ignorado por git) y solo se descarga una vez.
_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
_POSE_MODEL_DEFAULT = ROOT / "data" / "pose_landmarker_lite.task"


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

def _resize_max(frame, max_size):
    """Reduce frame para que su lado mayor no pase de max_size px. Devuelve igual si ya cabe."""
    if not max_size:
        return frame
    h, w = frame.shape[:2]
    scale = float(max_size) / max(h, w)
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def iter_video(path, target_fps, max_seconds=None, max_size=None):
    """
    Genera los frames del vídeo (RGB) remuestreados a target_fps, UNO A UNO.

    No carga el vídeo entero en RAM: eso era inviable con MPSC-RR, donde un vídeo
    de 1080p y 5 min pide ~30 GB si se guardan todos los frames a la vez. Como
    generador, en memoria solo vive el frame actual.

    max_seconds recorta la duración; max_size reduce la resolución (lado mayor en
    px). La respiración es movimiento de baja frecuencia: a resolución reducida se
    ve igual, y acota la memoria y el coste del flujo óptico con vídeos grandes.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el video en: {path}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if orig_fps <= 0 or total_frames <= 0:
        cap.release()
        raise ValueError("Metadatos de FPS o número de frames inválidos.")

    duration = total_frames / orig_fps
    if max_seconds:
        duration = min(duration, float(max_seconds))
    num_target = int(np.floor(duration * target_fps))
    target_times = np.arange(num_target) / target_fps
    target_indices = np.clip(np.round(target_times * orig_fps).astype(int), 0, total_frames - 1)

    try:
        current_idx = 0
        target_ptr = 0
        while target_ptr < len(target_indices):
            ret, frame = cap.read()
            if not ret:
                break
            # Un mismo frame puede corresponder a varios objetivos (si se upsamplea).
            while target_ptr < len(target_indices) and current_idx == target_indices[target_ptr]:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV usa BGR
                yield _resize_max(rgb, max_size)
                target_ptr += 1
            current_idx += 1
    finally:
        cap.release()


def read_video(path: str, target_fps: float) -> np.ndarray:
    """
    Devuelve TODOS los frames remuestreados a target_fps (RGB) en un único array.

    Mantener en RAM el vídeo entero solo es viable con clips cortos; para eso y para
    las pruebas. El pipeline (process_video) no usa esto: transmite con iter_video
    para no quedarse sin memoria con los vídeos grandes del dataset.
    """
    return np.array(list(iter_video(path, target_fps)))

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


def _ensure_pose_model(cfg) -> Path:
    """Devuelve la ruta al modelo .task de PoseLandmarker, descargándolo si falta."""
    custom = (cfg.get("roi") or {}).get("model_path")
    model_path = (ROOT / custom) if custom else _POSE_MODEL_DEFAULT
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".task.tmp")
    try:
        urlretrieve(_POSE_MODEL_URL, tmp_path)
        tmp_path.replace(model_path)
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"No se pudo descargar el modelo de MediaPipe Pose en {model_path}. "
            f"Descárgalo manualmente desde {_POSE_MODEL_URL} y guárdalo en esa ruta."
        ) from exc
    return model_path


class _TasksPoseWrapper:
    """
    Adaptador de mediapipe.tasks.vision.PoseLandmarker con la misma interfaz
    (.process(frame_rgb) y context manager) que el antiguo mp.solutions.pose.Pose.
    """

    def __init__(self, cfg, fps=None):
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision

        conf = float(cfg["roi"]["min_detection_confidence"])
        model_path = _ensure_pose_model(cfg)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=conf,
            min_pose_presence_confidence=conf,
            min_tracking_confidence=conf,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        step_fps = float(fps) if fps and fps > 0 else float(cfg["video"]["target_fps"])
        self._step_ms = max(1, int(round(1000.0 / step_fps)))
        self._ts_ms = 0

    def process(self, frame_rgb):
        rgb = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._ts_ms += self._step_ms
        res = self._landmarker.detect_for_video(mp_image, self._ts_ms)
        if not res.pose_landmarks:
            return SimpleNamespace(pose_landmarks=None)
        return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=res.pose_landmarks[0]))

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def _create_pose(cfg, fps=None):
    """
    Crea un detector de MediaPipe Pose compatible tanto con la API clásica
    (mp.solutions.pose.Pose) como con la API moderna (mediapipe.tasks.vision).
    """
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
        conf = float(cfg["roi"]["min_detection_confidence"])
        return mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=conf,
            min_tracking_confidence=conf,
        )
    return _TasksPoseWrapper(cfg, fps=fps)


def _get_pose(cfg):
    """
    Instancia de MediaPipe Pose reutilizable.

    Crearla cuesta caro, asi que se cachea. process_video crea la suya y la pasa
    por parametro; esta cache solo sirve para llamar a detect_roi de forma aislada
    (pruebas, inspeccion visual de la ROI sobre un frame concreto).
    """
    global _POSE
    if _POSE is None:
        _POSE = _create_pose(cfg)
    return _POSE


def detect_roi(frame, cfg, pose=None):
    """
    Devuelve el rectángulo de ROI (tórax/hombros) y si la detección es válida.

    Devuelve ((x, y, w, h), valid) en píxeles. La ROI va de hombro a hombro en
    horizontal y baja hacia el tórax una fracción roi.expand_down de la distancia
    entre hombros, de modo que su tamaño escala con la distancia a la cámara.

    Diseñada para la vista frontal, que es la del espejo: la persona está enfrente.
    El pipeline solo procesa vídeos 'front' (ver _discover_videos), así que no hay
    que contemplar perfiles ni posturas tumbadas.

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
    vis_a = getattr(a, "visibility", 1.0)
    vis_b = getattr(b, "visibility", 1.0)
    vis_a = 1.0 if vis_a is None else float(vis_a)
    vis_b = 1.0 if vis_b is None else float(vis_b)
    if min(vis_a, vis_b) < min_conf:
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

    roi_frames puede ser un array o un GENERADOR de recortes RGB: se recorre una
    sola vez y en memoria solo vive el recorte anterior, así que sirve para el
    streaming de process_video sin guardar todos los recortes.

    'optical_flow'   desplazamiento vertical acumulado de la ROI, en px. Farneback
                     entre recortes consecutivos da la componente vertical media
                     (una velocidad); el acumulado la convierte en desplazamiento,
                     que es lo que define el contrato. La deriva que introduce ese
                     acumulado es justo lo que quita el detrend de B4.
    'mean_intensity' intensidad media del recorte. Es el método base de comparación
                     (evaluation.baseline). Sus unidades no son px, pero para estimar
                     una FRECUENCIA eso es indiferente.
    """
    if method == "mean_intensity":
        vals = [float(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).mean()) for f in roi_frames]
        return np.array(vals, dtype=np.float64)

    if method != "optical_flow":
        raise ValueError(
            f"signal.method='{method}' desconocido: usa 'optical_flow' o 'mean_intensity'."
        )

    dy = []
    prev = None
    for f in roi_frames:
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        if prev is None:
            dy.append(0.0)                      # el primer recorte no tiene anterior
        else:
            flow = cv2.calcOpticalFlowFarneback(prev, g, None, **_FLOW_PARAMS)
            dy.append(float(flow[..., 1].mean()))  # [..., 1] = componente vertical
        prev = g
    return np.cumsum(np.array(dy, dtype=np.float64))


def global_motion(frames):
    """
    Magnitud de movimiento global, para el indicador de calidad (B5).

    Diferencia absoluta media entre frames consecutivos sobre el frame COMPLETO
    reducido a _MOTION_SIZE, normalizada a [0, 1]. Se reduce el frame para que la
    medida no la domine el ruido del sensor píxel a píxel.

    Como roi_to_signal, acepta un array o un generador: se recorre una vez y solo
    guarda el frame reducido anterior.

    No es señal, es metadato: avisa de que la persona se ha movido o girado y de
    que el tramo no es de fiar aunque la FFT saque un pico limpio.
    """
    m = []
    prev = None
    for f in frames:
        small = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), _MOTION_SIZE,
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        m.append(0.0 if prev is None else float(np.abs(small - prev).mean() / 255.0))
        prev = small
    if len(m) > 1:
        m[0] = m[1]                             # el primer frame no tiene anterior
    return np.array(m, dtype=np.float64)


def process_video(video_path, cfg):
    """
    Encadena B1-B3 sobre un vídeo y devuelve el DataFrame de la señal.

    Columnas [t, s_raw, roi_valid, global_motion], una fila por frame, según el
    contrato del README. t va a paso constante target_fps: de ello depende que la
    estimación de frecuencia de B4-B5 tenga sentido.

    Se hace en DOS PASADAS por el vídeo, transmitiendo (sin cargarlo entero en RAM):
      1. ROI por frame + global_motion. De las cajas válidas se fija una sola caja
         estable (_stable_box), que por construcción necesita haber visto todos los
         frames antes de recortar.
      2. Flujo óptico sobre esa caja fija, recorte a recorte.
    Leer el vídeo dos veces cuesta un poco más, pero la memoria queda acotada a unos
    pocos frames pase lo que pase con la duración o la resolución.
    """
    fps = float(cfg["video"]["target_fps"])
    max_s = cfg["video"].get("max_seconds")
    max_size = cfg["video"].get("max_size")

    # --- PASADA 1: detección de ROI (B2) + movimiento global (B3) ---
    roi_valid = []
    valid_boxes = []
    gm = []
    prev_small = None
    first_shape = None
    with _create_pose(cfg, fps=fps) as pose:
        for frame in iter_video(video_path, fps, max_s, max_size):
            if first_shape is None:
                first_shape = frame.shape
            box, valid = detect_roi(frame, cfg, pose=pose)
            roi_valid.append(1 if valid else 0)
            if valid:
                valid_boxes.append(box)
            # global_motion en línea para no releer el vídeo una 3ª vez; misma fórmula
            # que global_motion() (que se conserva para pruebas y para la webcam de B6).
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), _MOTION_SIZE,
                               interpolation=cv2.INTER_AREA).astype(np.float32)
            gm.append(0.0 if prev_small is None else float(np.abs(small - prev_small).mean() / 255.0))
            prev_small = small

    n = len(roi_valid)
    if n == 0:
        raise ValueError(f"El vídeo no devolvió ningún frame: {video_path}")
    if n > 1:
        gm[0] = gm[1]
    roi_valid = np.array(roi_valid, dtype=np.int8)
    gm = np.array(gm, dtype=np.float64)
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

    x, y, bw, bh = _stable_box(valid_boxes, first_shape)

    # --- PASADA 2: señal de la ROI fija (B3), en streaming ---
    def _roi_crops():
        for frame in iter_video(video_path, fps, max_s, max_size):
            yield frame[y:y + bh, x:x + bw]

    s = np.asarray(roi_to_signal(_roi_crops(), cfg["signal"]["method"]), dtype=np.float64)
    # Las dos pasadas usan el mismo remuestreo determinista, así que deben coincidir;
    # si por un vídeo raro no lo hacen, se alinea al mínimo en vez de fallar.
    if len(s) != n:
        k = min(len(s), n)
        s, roi_valid, gm, t = s[:k], roi_valid[:k], gm[:k], t[:k]
    s[roi_valid == 0] = np.nan                  # contrato: s_raw vacío si no hay ROI

    return pd.DataFrame({
        "t": t,
        "s_raw": s,
        "roi_valid": roi_valid,
        "global_motion": gm,
    })


def _discover_videos(dataset, cfg):
    """
    Lista [(ruta_vídeo, nombre_salida, vista)] del dataset MPSC-RR.

    Se guía por metadata.json, que enumera los 31 vídeos reales y su vista. Usarlo
    tiene dos ventajas sobre un rglob a ciegas: excluye dataset.mp4 (el vídeo-resumen
    del repositorio, que no es un sujeto) y da la vista de cada vídeo, que es lo que
    permite el filtrado.

    Filtro de vista: el servicio simula un ESPEJO, así que solo interesa la vista
    frontal. dataset.include_views (por defecto ['front']) selecciona las vistas a
    procesar; back, side y lying se descartan porque no se corresponden con alguien
    mirándose al espejo. Lista vacía o null = todas las vistas.
    """
    include = (cfg.get("dataset") or {}).get("include_views", ["front"])
    include = {v.lower() for v in include} if include else None

    meta = dataset / "metadata.json"
    if meta.is_file():
        info = json.loads(meta.read_text(encoding="utf-8"))
        vids_root = dataset / "dataset"          # los .mov viven en <dataset>/dataset/
        out = []
        for vid in info["videos"].values():
            view = str(vid.get("view_position", "")).lower()
            if include is not None and view not in include:
                continue
            fn = vid["filename"]
            path = vids_root / fn if (vids_root / fn).is_file() else dataset / fn
            out.append((path, vid["video_id"], view))
        return sorted(out, key=lambda t: t[1])

    # Sin metadata: rglob por extensión, excluyendo el vídeo-resumen. No hay vista,
    # así que no se puede filtrar; se avisa para no procesar en silencio lo que no toca.
    print("[main] aviso: no hay metadata.json; no se puede filtrar por vista.")
    vids = [p for p in dataset.rglob("*")
            if p.suffix.lower() in _VIDEO_EXTS and p.name.lower() != "dataset.mp4"]
    return sorted((p, "_".join(p.relative_to(dataset).with_suffix("").parts), "?")
                  for p in vids)


def main():
    cfg = load_config()
    dataset = ROOT / cfg["paths"]["dataset"]
    out_dir = ROOT / cfg["paths"]["signals"]
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = _discover_videos(dataset, cfg)
    if not videos:
        raise SystemExit(
            f"No hay vídeos que procesar en {dataset}. Revisa que el dataset esté "
            "descargado, paths.dataset en config.yaml y dataset.include_views "
            "(vistas seleccionadas)."
        )

    errors = []
    for i, (v, name, view) in enumerate(videos, 1):
        out = out_dir / f"{name}.csv"
        print(f"[{i}/{len(videos)}] {name} ({view}) -> {out.name}", flush=True)
        if not v.is_file():
            errors.append((name, FileNotFoundError(v)))
            print(f"    ERROR: no existe el fichero {v}", flush=True)
            continue
        try:
            df = process_video(v, cfg)
            df.to_csv(out, index=False)          # NaN -> campo vacío, según contrato
            print(f"    {len(df)} frames · ROI válida {df['roi_valid'].mean():.1%}", flush=True)
        except Exception as e:                   # un vídeo corrupto no corta la tanda
            errors.append((name, e))
            print(f"    ERROR: {type(e).__name__}: {e}", flush=True)

    print(f"\n{len(videos) - len(errors)}/{len(videos)} vídeos procesados -> {out_dir}")
    for name, e in errors:
        print(f"  con error: {name}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
