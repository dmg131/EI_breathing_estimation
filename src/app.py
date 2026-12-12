"""
B6 · Panel del servicio (demo de espejo inteligente).

Vista mínima con dos modos seleccionables desde la barra lateral:
  - Espejo en vivo: interfaz ambiental minimalista pensada para uso
    en tiempo real frente al espejo (webcam en vivo o sesión cargada).
  - Sesión interactiva · Línea de tiempo: reproducción paso a paso
    de una sesión (CSV de señal/RPM o vídeo) para observar la evolución, la
    regla de abstención y el modo enfocado de respiración guiada.

Fuente: webcam en vivo, vídeo del dataset o CSV de señal/RPM.
Privacidad por diseño: todo el procesado es local y nunca se almacena imagen
ni vídeo del usuario, únicamente la serie temporal derivada.

Ejecución:  streamlit run src/app.py
"""

from __future__ import annotations

import copy
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src import ROOT, load_config
    from src.estimate import estimate_signal
    from src import signal_extraction
else:
    from . import ROOT, load_config
    from .estimate import estimate_signal
    from . import signal_extraction

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import mediapipe as mp
except ImportError:
    mp = None


MODE_MIRROR_LIVE = "Espejo en vivo"
MODE_SESSION_TIMELINE = "Sesión interactiva · Línea de tiempo"

SOURCE_WEBCAM = "Webcam en vivo"
SOURCE_SIGNAL_CSV = "Señal cruda CSV (B4-B5 en vivo)"
SOURCE_RPM_CSV = "RPM precalculado CSV"
SOURCE_VIDEO = "Vídeo local"

BREATHING_PRESETS = {
    "Relajación (4-2-6 · 5 rpm)": (4, 2, 6, 0),
    "Respiración cuadrada (4-4-4-4 · 3,8 rpm)": (4, 4, 4, 4),
    "Calma suave (4-0-6 · 6 rpm)": (4, 0, 6, 0),
    "Equilibrio (5-0-5 · 6 rpm)": (5, 0, 5, 0),
}


# ---------------------------------------------------------------------------
# Estilos visuales
# ---------------------------------------------------------------------------

def _inject_styles(dark_mirror: bool) -> None:
    """Aplica estética de espejo oscuro o panel limpio."""
    if dark_mirror:
        st.markdown(
            """
            <style>
            .stApp {
                background: radial-gradient(circle at 20% 10%, #132033 0%, #0b0f17 55%, #070a10 100%);
                color: #e2e8f0;
            }
            section[data-testid="stSidebar"] {
                background-color: #0e1420;
                border-right: 1px solid rgba(148, 163, 184, 0.14);
            }
            .mirror-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 0.75rem;
                margin-bottom: 1.25rem;
                padding-bottom: 0.85rem;
                border-bottom: 1px solid rgba(148, 163, 184, 0.15);
            }
            .mirror-title {
                font-size: 1.65rem;
                font-weight: 600;
                letter-spacing: 0.02em;
                color: #f8fafc;
                margin: 0;
            }
            .mirror-caption {
                font-size: 0.9rem;
                color: #94a3b8;
                margin: 0.15rem 0 0 0;
            }
            .privacy-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                padding: 0.35rem 0.85rem;
                border-radius: 999px;
                font-size: 0.8rem;
                color: #cbd5e1;
                background: rgba(30, 41, 59, 0.75);
                border: 1px solid rgba(148, 163, 184, 0.22);
            }
            .mirror-card {
                background: rgba(15, 23, 42, 0.72);
                border: 1px solid rgba(148, 163, 184, 0.18);
                border-radius: 20px;
                padding: 2rem 1.75rem;
                text-align: center;
                backdrop-filter: blur(12px);
                margin-bottom: 1.25rem;
            }
            .mirror-card.reliable {
                border-color: rgba(56, 189, 248, 0.35);
                box-shadow: 0 10px 35px rgba(14, 165, 233, 0.08);
            }
            .mirror-card.unreliable {
                border-color: rgba(245, 158, 11, 0.42);
                box-shadow: 0 10px 35px rgba(245, 158, 11, 0.08);
            }
            .mirror-card.buffering {
                border-color: rgba(148, 163, 184, 0.28);
            }
            .rpm-value {
                font-size: 4.1rem;
                font-weight: 700;
                line-height: 1.05;
                color: #f8fafc;
                letter-spacing: -0.02em;
            }
            .rpm-unit {
                font-size: 1.35rem;
                font-weight: 400;
                color: #94a3b8;
                margin-left: 0.35rem;
            }
            .rpm-unreliable-title {
                font-size: 2.1rem;
                font-weight: 600;
                color: #fbbf24;
                margin: 0.35rem 0;
            }
            .status-badge {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                margin-top: 0.85rem;
                padding: 0.32rem 0.9rem;
                border-radius: 999px;
                font-size: 0.86rem;
                font-weight: 500;
            }
            .status-badge.ok {
                background: rgba(20, 184, 166, 0.16);
                color: #5eead4;
                border: 1px solid rgba(45, 212, 191, 0.32);
            }
            .status-badge.warn {
                background: rgba(245, 158, 11, 0.16);
                color: #fcd34d;
                border: 1px solid rgba(251, 191, 36, 0.35);
            }
            .status-badge.wait {
                background: rgba(148, 163, 184, 0.14);
                color: #cbd5e1;
                border: 1px solid rgba(148, 163, 184, 0.28);
            }
            .rpm-subtext {
                color: #94a3b8;
                font-size: 0.92rem;
                margin-top: 0.65rem;
            }
            .soft-section-title {
                font-size: 1.02rem;
                font-weight: 600;
                color: #cbd5e1;
                margin: 0.25rem 0 0.65rem 0;
                letter-spacing: 0.01em;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <style>
            .mirror-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 0.75rem;
                margin-bottom: 1rem;
                padding-bottom: 0.75rem;
                border-bottom: 1px solid rgba(148, 163, 184, 0.25);
            }
            .mirror-title {
                font-size: 1.65rem;
                font-weight: 650;
                margin: 0;
            }
            .mirror-caption {
                font-size: 0.9rem;
                opacity: 0.75;
                margin: 0.15rem 0 0 0;
            }
            .privacy-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                padding: 0.32rem 0.85rem;
                border-radius: 999px;
                font-size: 0.8rem;
                background: rgba(148, 163, 184, 0.14);
                border: 1px solid rgba(148, 163, 184, 0.3);
            }
            .timeline-card {
                border-radius: 16px;
                padding: 1.35rem 1.5rem;
                border: 1px solid rgba(148, 163, 184, 0.28);
                margin-bottom: 1rem;
            }
            .timeline-card.reliable {
                border-left: 6px solid #0d9488;
                background: rgba(20, 184, 166, 0.08);
            }
            .timeline-card.unreliable {
                border-left: 6px solid #d97706;
                background: rgba(245, 158, 11, 0.10);
            }
            .timeline-card.buffering {
                border-left: 6px solid #64748b;
                background: rgba(148, 163, 184, 0.08);
            }
            .timeline-rpm {
                font-size: 2.8rem;
                font-weight: 700;
                line-height: 1.1;
            }
            .timeline-warn {
                font-size: 1.75rem;
                font-weight: 650;
                color: #d97706;
            }
            .timeline-sub {
                font-size: 0.92rem;
                opacity: 0.82;
                margin-top: 0.45rem;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )


def _render_header(mode_label: str) -> None:
    st.markdown(
        f"""
        <div class="mirror-header">
            <div>
                <div class="mirror-title">Espejo inteligente · Frecuencia respiratoria</div>
                <div class="mirror-caption">Apoyo al autocuidado · no es un diagnóstico &nbsp;·&nbsp; {mode_label}</div>
            </div>
            <div class="privacy-pill">Procesado local · sin almacenamiento de imagen</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Puente con B1-B3 (signal_extraction.py) y fallback autónomo con OpenCV
# ---------------------------------------------------------------------------

class _LiveSignalExtractor:
    """
    Extrae frame a frame la señal 1-D de respiración [t, s_raw, roi_valid, global_motion].

    Prioridad de detección de ROI:
      1. signal_extraction.detect_roi(frame, cfg) si el Frente 1 ya lo implementó.
      2. MediaPipe Pose (hombros 11 y 12) si está disponible en el entorno.
      3. Cascada Haar frontal (OpenCV) anclando el tórax debajo del rostro.
      4. ROI centrada en zona torácica superior como respaldo estable.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.use_external_detect_roi = True
        self.backend_label = "signal_extraction.py"
        self.prev_gray_small: np.ndarray | None = None
        self.prev_roi_gray: np.ndarray | None = None
        self.cum_displacement = 0.0
        self.last_roi: tuple[int, int, int, int] | None = None

        self._mp_pose = None
        self._face_cascade = None

    def _init_fallback_detectors(self) -> None:
        if self._mp_pose is not None or self._face_cascade is not None:
            return

        if mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            try:
                conf = float(self.cfg["roi"].get("min_detection_confidence", 0.5))
                self._mp_pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=0,
                    min_detection_confidence=conf,
                    min_tracking_confidence=conf,
                )
                self.backend_label = "Fallback local · MediaPipe Pose + OpenCV"
                return
            except Exception:
                self._mp_pose = None

        if cv2 is not None and hasattr(cv2, "data"):
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade_path.exists():
                cascade = cv2.CascadeClassifier(str(cascade_path))
                if not cascade.empty():
                    self._face_cascade = cascade
                    self.backend_label = "Fallback local · OpenCV (rostro -> tórax)"
                    return

        self.backend_label = "Fallback local · OpenCV (ROI torácica centrada)"

    def close(self) -> None:
        if self._mp_pose is not None:
            try:
                self._mp_pose.close()
            except Exception:
                pass
            self._mp_pose = None

    @staticmethod
    def _clip_roi(
        x1: int, y1: int, x2: int, y2: int, w: int, h: int
    ) -> tuple[int, int, int, int] | None:
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(0, min(w, int(x2)))
        y2 = max(0, min(h, int(y2)))
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            return None
        return (x1, y1, x2, y2)

    @staticmethod
    def _normalize_external_roi(
        roi_raw: Any, w: int, h: int
    ) -> tuple[int, int, int, int] | None:
        if roi_raw is None or len(roi_raw) != 4:
            return None
        a, b, c, d = [int(round(v)) for v in roi_raw]
        # Soporta tanto (x1, y1, x2, y2) como (x, y, rw, rh)
        if c > a and d > b and c <= w and d <= h:
            return _LiveSignalExtractor._clip_roi(a, b, c, d, w, h)
        return _LiveSignalExtractor._clip_roi(a, b, a + c, b + d, w, h)

    def _detect_roi(
        self, frame_bgr: np.ndarray
    ) -> tuple[tuple[int, int, int, int] | None, int]:
        h, w = frame_bgr.shape[:2]

        if self.use_external_detect_roi:
            try:
                result = signal_extraction.detect_roi(frame_bgr, self.cfg)
                if isinstance(result, tuple) and len(result) == 2:
                    roi_raw, valid = result
                    roi = self._normalize_external_roi(roi_raw, w, h) if valid else None
                    return roi, int(bool(valid) and roi is not None)
            except NotImplementedError:
                self.use_external_detect_roi = False
                self._init_fallback_detectors()
            except Exception:
                self.use_external_detect_roi = False
                self._init_fallback_detectors()

        self._init_fallback_detectors()
        expand_down = float(self.cfg["roi"].get("expand_down", 0.35))

        if self._mp_pose is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self._mp_pose.process(rgb)
            if res.pose_landmarks:
                lms = res.pose_landmarks.landmark
                idx_a, idx_b = self.cfg["roi"].get("landmarks", [11, 12])
                la, lb = lms[idx_a], lms[idx_b]
                min_conf = float(self.cfg["roi"].get("min_detection_confidence", 0.5))
                if la.visibility >= min_conf and lb.visibility >= min_conf:
                    xa, ya = la.x * w, la.y * h
                    xb, yb = lb.x * w, lb.y * h
                    x_min, x_max = min(xa, xb), max(xa, xb)
                    y_mid = 0.5 * (ya + yb)
                    sh_dist = max(40.0, float(np.hypot(xb - xa, yb - ya)))
                    y1 = y_mid - 0.12 * sh_dist
                    y2 = y_mid + expand_down * sh_dist
                    roi = self._clip_roi(int(x_min), int(y1), int(x_max), int(y2), w, h)
                    if roi is not None:
                        self.last_roi = roi
                        return roi, 1
            return None, 0

        if self._face_cascade is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60)
            )
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
                x1 = fx - int(0.45 * fw)
                x2 = fx + fw + int(0.45 * fw)
                y1 = fy + int(1.05 * fh)
                y2 = y1 + int(max(0.65, expand_down * 2.2) * fh)
                roi = self._clip_roi(x1, y1, x2, y2, w, h)
                if roi is not None:
                    self.last_roi = roi
                    return roi, 1
            return None, 0

        # Respaldo geométrico: zona central de hombros y parte alta del tórax
        roi = self._clip_roi(
            int(0.28 * w), int(0.55 * h), int(0.72 * w), int(0.88 * h), w, h
        )
        return roi, 1 if roi is not None else 0

    def step(
        self, frame_bgr: np.ndarray, t_sec: float
    ) -> tuple[dict[str, float | int], tuple[int, int, int, int] | None]:
        """Procesa un frame sin almacenarlo y devuelve la fila de señal + ROI."""
        gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_small = cv2.resize(gray_full, (160, 120), interpolation=cv2.INTER_AREA)

        if self.prev_gray_small is None:
            g_motion = 0.0
        else:
            diff = cv2.absdiff(gray_small, self.prev_gray_small)
            g_motion = float(np.clip(np.mean(diff) / 255.0, 0.0, 1.0))
        self.prev_gray_small = gray_small

        roi, roi_valid = self._detect_roi(frame_bgr)
        method = self.cfg["signal"].get("method", "optical_flow")
        s_raw = np.nan

        if roi_valid and roi is not None:
            x1, y1, x2, y2 = roi
            roi_gray = cv2.resize(
                gray_full[y1:y2, x1:x2], (96, 64), interpolation=cv2.INTER_AREA
            )
            if method == "mean_intensity":
                s_raw = float(np.mean(roi_gray))
            else:
                if self.prev_roi_gray is not None:
                    flow = cv2.calcOpticalFlowFarneback(
                        self.prev_roi_gray,
                        roi_gray,
                        None,
                        pyr_scale=0.5,
                        levels=2,
                        winsize=13,
                        iterations=2,
                        poly_n=5,
                        poly_sigma=1.1,
                        flags=0,
                    )
                    # Integramos la velocidad vertical media -> desplazamiento vertical
                    dy = float(np.mean(flow[..., 1]))
                    self.cum_displacement += dy
                s_raw = float(self.cum_displacement)
            self.prev_roi_gray = roi_gray
        else:
            self.prev_roi_gray = None

        row = {
            "t": float(t_sec),
            "s_raw": float(s_raw) if np.isfinite(s_raw) else np.nan,
            "roi_valid": int(roi_valid),
            "global_motion": float(g_motion),
        }
        return row, roi


def _resample_signal_df(raw_df: pd.DataFrame, target_fps: float) -> pd.DataFrame:
    """Remuestrea un buffer con marcas temporales reales a una malla fija target_fps."""
    if raw_df.empty or len(raw_df) < 2:
        return raw_df.copy()

    t = raw_df["t"].to_numpy(dtype=float)
    order = np.argsort(t)
    t = t[order]
    s = raw_df["s_raw"].to_numpy(dtype=float)[order]
    roi = raw_df["roi_valid"].to_numpy(dtype=float)[order]
    mot = raw_df["global_motion"].to_numpy(dtype=float)[order]

    t_end = float(t[-1] - t[0])
    if t_end <= 0:
        return raw_df.copy()

    t_rel = t - t[0]
    t_grid = np.arange(0.0, t_end + 1e-9, 1.0 / target_fps)

    # Remuestreo vecino más cercano para roi_valid y lineal para señal/movimiento
    idx_near = np.clip(np.searchsorted(t_rel, t_grid), 0, len(t_rel) - 1)
    roi_grid = (roi[idx_near] > 0).astype(int)
    mot_grid = np.interp(t_grid, t_rel, np.nan_to_num(mot, nan=0.0))

    valid_s = np.isfinite(s) & (roi > 0)
    if np.sum(valid_s) >= 2:
        s_grid = np.interp(t_grid, t_rel[valid_s], s[valid_s])
        s_grid = np.where(roi_grid > 0, s_grid, np.nan)
    else:
        s_grid = np.full_like(t_grid, np.nan, dtype=float)

    return pd.DataFrame(
        {
            "t": t_grid,
            "s_raw": s_grid,
            "roi_valid": roi_grid,
            "global_motion": mot_grid,
        }
    )


def _extract_video_signal(video_path: Path, cfg: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    """
    Extrae la señal 1-D de un vídeo usando B1-B3 si está implementado o
    el extractor local con OpenCV como respaldo. No guarda frames.
    """
    try:
        df = signal_extraction.process_video(str(video_path), cfg)
        if isinstance(df, pd.DataFrame) and not df.empty:
            return df, "src/signal_extraction.py"
    except NotImplementedError:
        pass

    if cv2 is None:
        raise RuntimeError(
            "OpenCV (opencv-python) no está instalado para procesar el vídeo localmente."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el vídeo: {video_path.name}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if native_fps <= 1.0 or not np.isfinite(native_fps):
        native_fps = float(cfg["video"]["target_fps"])

    target_fps = float(cfg["video"]["target_fps"])
    max_seconds = cfg["video"].get("max_seconds")
    step_frames = max(1, int(round(native_fps / target_fps)))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    extractor = _LiveSignalExtractor(cfg)
    rows: list[dict[str, float | int]] = []
    progress = st.progress(0.0, text="Extrayendo señal respiratoria del vídeo (procesado local)...")

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_sec = frame_idx / native_fps
            if max_seconds is not None and t_sec > float(max_seconds):
                break
            if frame_idx % step_frames == 0:
                row, _ = extractor.step(frame, t_sec)
                rows.append(row)
                if total_frames > 0:
                    progress.progress(
                        min(1.0, frame_idx / total_frames),
                        text=f"Extrayendo señal local... {t_sec:.0f} s",
                    )
            frame_idx += 1
    finally:
        cap.release()
        extractor.close()
        progress.empty()

    raw_df = pd.DataFrame(rows)
    return _resample_signal_df(raw_df, target_fps), extractor.backend_label


# ---------------------------------------------------------------------------
# Descubrimiento y carga de ficheros
# ---------------------------------------------------------------------------

def _discover_csvs(folder: Path, extra_file: Path | None = None) -> list[Path]:
    found: list[Path] = []
    if folder.exists():
        found.extend(sorted(folder.glob("*.csv")))
    if extra_file is not None and extra_file.exists():
        if all(p.resolve() != extra_file.resolve() for p in found):
            found.append(extra_file)
    return found


def _discover_videos(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def _infer_fs(df: pd.DataFrame, default_fs: float) -> float:
    if len(df) >= 2 and "t" in df.columns:
        dt = float(np.median(np.diff(df["t"].to_numpy(dtype=float))))
        if dt > 0 and np.isfinite(dt):
            return 1.0 / dt
    return default_fs


def _describe_rpm_pace(rpm: float) -> str:
    """Descripción cualitativa prudente (no diagnóstica) del ritmo."""
    if rpm < 10.0:
        return "Ritmo pausado"
    if rpm <= 20.0:
        return "Ritmo habitual en reposo"
    return "Ritmo acelerado"


# ---------------------------------------------------------------------------
# Funciones principales del contrato B6 (src/app.py)
# ---------------------------------------------------------------------------

def sidebar(cfg: dict[str, Any]) -> dict[str, Any]:
    """Selección de modo, fuente (webcam / CSV / vídeo) y parámetros visibles."""
    runtime_cfg = copy.deepcopy(cfg)

    with st.sidebar:
        st.markdown("### Modo del servicio")
        mode = st.radio(
            "Vista de demostración",
            options=[MODE_MIRROR_LIVE, MODE_SESSION_TIMELINE],
            index=0,
            help=(
                "Diseño A: interfaz ambiental minimalista para espejo en vivo. "
                "Diseño B: recorrido temporal interactivo sobre una sesión."
            ),
        )

        # Cuando cambia el modo, proponemos la fuente más natural sin bloquear cambios
        if "source_type" not in st.session_state:
            st.session_state["source_type"] = (
                SOURCE_WEBCAM if mode == MODE_MIRROR_LIVE else SOURCE_SIGNAL_CSV
            )
        prev_mode = st.session_state.get("_prev_mode")
        if prev_mode is not None and prev_mode != mode:
            st.session_state["source_type"] = (
                SOURCE_WEBCAM if mode == MODE_MIRROR_LIVE else SOURCE_SIGNAL_CSV
            )
            st.session_state["timeline_playing"] = False
            st.session_state["breathing_active"] = False
            if mode == MODE_SESSION_TIMELINE:
                st.session_state["webcam_running"] = False
        st.session_state["_prev_mode"] = mode

        st.markdown("### Fuente de entrada")
        source_options = [
            SOURCE_WEBCAM,
            SOURCE_SIGNAL_CSV,
            SOURCE_RPM_CSV,
            SOURCE_VIDEO,
        ]
        if st.session_state["source_type"] not in source_options:
            st.session_state["source_type"] = SOURCE_WEBCAM
        source_type = st.selectbox(
            "Origen de la señal",
            options=source_options,
            key="source_type",
        )

        source_payload: dict[str, Any] = {"type": source_type}

        if source_type == SOURCE_WEBCAM:
            cam_index = st.number_input("Índice de cámara", min_value=0, max_value=5, value=0, step=1)
            show_preview = st.toggle(
                "Mostrar guía de encuadre (no se guarda)",
                value=False,
                help="Por privacidad viene desactivada. Actívala solo para comprobar la ROI en directo.",
            )
            source_payload["camera_index"] = int(cam_index)
            source_payload["show_preview"] = bool(show_preview)

        elif source_type == SOURCE_SIGNAL_CSV:
            sig_files = _discover_csvs(
                ROOT / cfg["paths"]["signals"],
                extra_file=ROOT / "fixtures" / "signal_example.csv",
            )
            labels = [str(p.relative_to(ROOT)) for p in sig_files]
            selected_label = st.selectbox(
                "Fichero de señal (Contrato 1)",
                options=labels + ["Subir CSV propio..."],
                index=0,
            )
            if selected_label == "Subir CSV propio...":
                uploaded = st.file_uploader("CSV con columnas [t, s_raw, roi_valid, global_motion]", type=["csv"])
                source_payload["uploaded"] = uploaded
                source_payload["path"] = None
            else:
                source_payload["path"] = ROOT / selected_label
                source_payload["uploaded"] = None

        elif source_type == SOURCE_RPM_CSV:
            rpm_files = _discover_csvs(
                ROOT / cfg["paths"]["rpm"],
                extra_file=ROOT / "fixtures" / "rpm_example.csv",
            )
            labels = [str(p.relative_to(ROOT)) for p in rpm_files]
            selected_label = st.selectbox(
                "Fichero de RPM (Contrato 2)",
                options=labels + ["Subir CSV propio..."],
                index=0,
            )
            if selected_label == "Subir CSV propio...":
                uploaded = st.file_uploader("CSV con columnas [t_centro, rpm, snr_db, reliable]", type=["csv"])
                source_payload["uploaded"] = uploaded
                source_payload["path"] = None
            else:
                source_payload["path"] = ROOT / selected_label
                source_payload["uploaded"] = None

        elif source_type == SOURCE_VIDEO:
            videos = _discover_videos(ROOT / cfg["paths"]["dataset"])
            v_labels = [str(p.relative_to(ROOT)) for p in videos]
            selected_v = st.selectbox(
                "Vídeo del dataset",
                options=(v_labels + ["Subir vídeo local..."]) if v_labels else ["Subir vídeo local..."],
                index=0,
            )
            if selected_v == "Subir vídeo local...":
                uploaded_v = st.file_uploader("Vídeo RGB (procesado local, no se guarda)", type=["mp4", "avi", "mov", "mkv"])
                source_payload["uploaded"] = uploaded_v
                source_payload["path"] = None
            else:
                source_payload["path"] = ROOT / selected_v
                source_payload["uploaded"] = None

        st.divider()
        st.markdown("### Parámetros del pipeline")
        st.caption("Valores iniciales cargados de `config.yaml`")

        with st.expander("Ventana y filtrado (B4)", expanded=False):
            win_len = st.slider(
                "Duración de ventana (s)",
                min_value=10,
                max_value=60,
                value=int(cfg["window"]["length_s"]),
                step=5,
                help="Mayor ventana = mejor resolución espectral, mayor latencia inicial.",
            )
            overlap = st.slider(
                "Solape de ventana",
                min_value=0.0,
                max_value=0.85,
                value=float(cfg["window"]["overlap"]),
                step=0.05,
            )
            band_low, band_high = st.slider(
                "Banda respiratoria (Hz)",
                min_value=0.05,
                max_value=0.80,
                value=(float(cfg["filter"]["band"][0]), float(cfg["filter"]["band"][1])),
                step=0.05,
                help="Por defecto 0,10–0,50 Hz (6–30 rpm).",
            )
            if band_low >= band_high:
                if band_low >= 0.80:
                    band_low, band_high = 0.75, 0.80
                else:
                    band_high = round(min(0.80, band_low + 0.05), 2)
            runtime_cfg["window"]["length_s"] = int(win_len)
            runtime_cfg["window"]["overlap"] = float(overlap)
            runtime_cfg["filter"]["band"] = [float(band_low), float(band_high)]

        with st.expander("Regla de abstención / calidad (B5)", expanded=True):
            min_snr = st.slider(
                "SNR mínimo (dB)",
                min_value=0.0,
                max_value=20.0,
                value=float(cfg["quality"]["min_snr_db"]),
                step=0.5,
            )
            max_motion = st.slider(
                "Movimiento global máximo",
                min_value=0.01,
                max_value=0.25,
                value=float(cfg["quality"]["max_global_motion"]),
                step=0.01,
                format="%.2f",
            )
            min_roi = st.slider(
                "Validez mínima de ROI",
                min_value=0.3,
                max_value=1.0,
                value=float(cfg["quality"]["min_roi_valid_ratio"]),
                step=0.05,
                format="%.2f",
            )
            runtime_cfg["quality"]["min_snr_db"] = float(min_snr)
            runtime_cfg["quality"]["max_global_motion"] = float(max_motion)
            runtime_cfg["quality"]["min_roi_valid_ratio"] = float(min_roi)

        st.divider()
        st.caption(
            f"FPS objetivo: `{runtime_cfg['video']['target_fps']} Hz` · "
            f"Método: `{runtime_cfg['signal']['method']}`"
        )

    return {
        "mode": mode,
        "source": source_payload,
        "cfg": runtime_cfg,
    }


def show_current_rpm(
    rpm: float | None,
    reliable: bool | int | None,
    *,
    dark_mirror: bool = True,
    buffering_text: str | None = None,
    reason: str | None = None,
    t_label: str | None = None,
) -> None:
    """
    Muestra el valor actual de rpm.
    Si no es fiable (reliable == 0 / False), se abstiene y muestra
    'Medida poco fiable' en lugar del número.
    """
    is_ok = bool(reliable) and rpm is not None and np.isfinite(rpm)
    time_suffix = f" · {t_label}" if t_label else ""

    if dark_mirror:
        if buffering_text is not None:
            st.markdown(
                f"""
                <div class="mirror-card buffering">
                    <div class="rpm-unreliable-title" style="color:#cbd5e1;">Preparando estimación</div>
                    <div class="status-badge wait">Recopilando ventana inicial</div>
                    <div class="rpm-subtext">{buffering_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif is_ok:
            pace = _describe_rpm_pace(float(rpm))
            st.markdown(
                f"""
                <div class="mirror-card reliable">
                    <div class="rpm-value">{float(rpm):.1f}<span class="rpm-unit">rpm</span></div>
                    <div class="status-badge ok">● Señal fiable{time_suffix}</div>
                    <div class="rpm-subtext">{pace} · estimación orientativa de bienestar</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            detail = reason or "Movimiento detectado, habla o señal débil. El espejo se abstiene de mostrar un valor."
            st.markdown(
                f"""
                <div class="mirror-card unreliable">
                    <div class="rpm-unreliable-title">Medida poco fiable</div>
                    <div class="status-badge warn">▲ Abstención activa{time_suffix}</div>
                    <div class="rpm-subtext">{detail}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        if buffering_text is not None:
            st.markdown(
                f"""
                <div class="timeline-card buffering">
                    <div class="timeline-warn" style="color:#64748b;">Esperando ventana completa</div>
                    <div class="timeline-sub">{buffering_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif is_ok:
            pace = _describe_rpm_pace(float(rpm))
            st.markdown(
                f"""
                <div class="timeline-card reliable">
                    <div class="timeline-rpm">{float(rpm):.1f} <span style="font-size:1.1rem;font-weight:400;">rpm</span></div>
                    <div class="timeline-sub"><strong>Señal fiable</strong>{time_suffix} · {pace}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            detail = reason or "Se ha detectado movimiento o baja calidad de señal; el sistema se abstiene."
            st.markdown(
                f"""
                <div class="timeline-card unreliable">
                    <div class="timeline-warn">Medida poco fiable</div>
                    <div class="timeline-sub"><strong>Abstención activa</strong>{time_suffix} · {detail}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def show_evolution(
    history: pd.DataFrame,
    *,
    current_t: float | None = None,
    dark_mirror: bool = True,
    band_rpm: tuple[float, float] = (6.0, 30.0),
) -> None:
    """
    Curva de evolución temporal de rpm con los tramos descartados marcados.
    Las ventanas con reliable == 0 no se conectan como medida válida; su tramo
    temporal se sombrea claramente para visibilizar la abstención.
    """
    if history is None or history.empty:
        st.info("Aún no hay ventanas estimadas para mostrar la curva de evolución.")
        return

    df = history.sort_values("t_centro").reset_index(drop=True)
    if current_t is not None:
        df_vis = df[df["t_centro"] <= current_t + 1e-6].copy()
    else:
        df_vis = df.copy()

    if df_vis.empty:
        st.info("Mueve la línea de tiempo o inicia la sesión para ver la evolución.")
        return

    t_all = df["t_centro"].to_numpy(dtype=float)
    step = float(np.median(np.diff(t_all))) if len(t_all) >= 2 else 15.0
    half_step = 0.5 * step

    bg_color = "#0f172a" if dark_mirror else "#ffffff"
    fg_color = "#cbd5e1" if dark_mirror else "#1e293b"
    grid_color = "#334155" if dark_mirror else "#e2e8f0"
    line_color = "#38bdf8" if dark_mirror else "#0f766e"
    discard_color = "#f59e0b"

    fig, ax = plt.subplots(figsize=(9.5, 3.6), dpi=120)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    # 1. Tramos descartados (reliable == 0) sombreados en el eje temporal
    unreliable_rows = df_vis[df_vis["reliable"] == 0]
    shaded_labeled = False
    for _, row in unreliable_rows.iterrows():
        tc = float(row["t_centro"])
        ax.axvspan(
            tc - half_step,
            tc + half_step,
            color=discard_color,
            alpha=0.18 if dark_mirror else 0.16,
            hatch="//",
            edgecolor=discard_color,
            linewidth=0.0,
            label="Tramo descartado (poco fiable)" if not shaded_labeled else None,
        )
        shaded_labeled = True

    # 2. Serie fiable (con huecos NaN donde reliable == 0 para no inventar continuidad)
    t_vis = df_vis["t_centro"].to_numpy(dtype=float)
    rpm_masked = np.where(
        df_vis["reliable"].to_numpy(dtype=int) == 1,
        df_vis["rpm"].to_numpy(dtype=float),
        np.nan,
    )
    ax.plot(
        t_vis,
        rpm_masked,
        color=line_color,
        linewidth=2.4,
        marker="o",
        markersize=6.5,
        markerfacecolor=line_color,
        markeredgecolor=bg_color,
        markeredgewidth=1.2,
        label="Frecuencia fiable (rpm)",
        zorder=4,
    )

    # 3. Marcador del instante actual en modo línea de tiempo
    if current_t is not None:
        ax.axvline(
            current_t,
            color="#94a3b8",
            linestyle="--",
            linewidth=1.3,
            alpha=0.85,
            label=f"Instante actual ({current_t:.0f} s)",
            zorder=3,
        )
        x_max = max(float(t_all[-1]) + half_step, float(current_t) + half_step)
        ax.set_xlim(max(0.0, float(t_all[0]) - half_step), x_max)
    else:
        ax.set_xlim(max(0.0, float(t_vis[0]) - half_step), float(t_vis[-1]) + half_step)

    valid_vals = rpm_masked[np.isfinite(rpm_masked)]
    if len(valid_vals) > 0:
        y_lo = max(band_rpm[0] - 1.0, float(np.min(valid_vals)) - 3.5)
        y_hi = min(band_rpm[1] + 2.0, float(np.max(valid_vals)) + 3.5)
        if (y_hi - y_lo) < 8.0:
            mid = 0.5 * (y_lo + y_hi)
            y_lo, y_hi = max(4.0, mid - 4.0), min(32.0, mid + 4.0)
        ax.set_ylim(y_lo, y_hi)
    else:
        ax.set_ylim(band_rpm[0], band_rpm[1])

    ax.set_xlabel("Tiempo (s)", color=fg_color, fontsize=9.5)
    ax.set_ylabel("Respiración (rpm)", color=fg_color, fontsize=9.5)
    ax.tick_params(colors=fg_color, labelsize=9)
    ax.grid(True, linestyle=":", color=grid_color, alpha=0.6)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(grid_color)

    leg = ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=bg_color,
        edgecolor=grid_color,
        fontsize=8.5,
    )
    for text in leg.get_texts():
        text.set_color(fg_color)

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _render_breathing_widget(
    inhale_s: int,
    hold1_s: int,
    exhale_s: int,
    hold2_s: int,
    dark_mirror: bool,
    focused: bool,
) -> None:
    """Guía visual suave en HTML/JS local (60 fps sin recargar Streamlit)."""
    bg = "#0f172a" if dark_mirror else "#f8fafc"
    text_main = "#f8fafc" if dark_mirror else "#0f172a"
    text_sub = "#94a3b8" if dark_mirror else "#475569"
    border = "rgba(148,163,184,0.22)" if dark_mirror else "rgba(148,163,184,0.35)"
    height = 360 if focused else 290
    ring_size = 185 if focused else 145

    html = f"""
    <div style="
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background: {bg};
        color: {text_main};
        border: 1px solid {border};
        border-radius: 18px;
        padding: 20px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        height: {height - 44}px;
        box-sizing: border-box;
    ">
        <div id="orb" style="
            width: {ring_size}px;
            height: {ring_size}px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(56,189,248,0.42) 0%, rgba(20,184,166,0.18) 65%, rgba(20,184,166,0.03) 100%);
            border: 2px solid rgba(56,189,248,0.75);
            box-shadow: 0 0 36px rgba(56,189,248,0.25);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            transform: scale(0.74);
            transition: transform 0.25s linear, border-color 0.4s ease;
        ">
            <div id="phase" style="font-size: 1.2rem; font-weight: 600; letter-spacing: 0.02em;">Inhala</div>
            <div id="counter" style="font-size: 2.1rem; font-weight: 700; margin-top: 2px;">{inhale_s}</div>
        </div>
        <div id="hint" style="margin-top: 16px; font-size: 0.92rem; color: {text_sub}; text-align: center;">
            Sigue el círculo a tu ritmo · puedes pausar o salir cuando quieras
        </div>
        <div id="cycles" style="margin-top: 6px; font-size: 0.82rem; color: {text_sub};">
            Ciclos completados: 0
        </div>
    </div>
    <script>
    (function() {{
        const phases = [
            {{ name: "Inhala suavemente", dur: {inhale_s}, from: 0.72, to: 1.08, color: "rgba(56,189,248,0.85)" }},
            {{ name: "Mantén", dur: {hold1_s}, from: 1.08, to: 1.08, color: "rgba(45,212,191,0.85)" }},
            {{ name: "Exhala despacio", dur: {exhale_s}, from: 1.08, to: 0.72, color: "rgba(99,102,241,0.80)" }},
            {{ name: "Pausa", dur: {hold2_s}, from: 0.72, to: 0.72, color: "rgba(148,163,184,0.70)" }}
        ].filter(p => p.dur > 0);

        const orb = document.getElementById("orb");
        const phaseEl = document.getElementById("phase");
        const counterEl = document.getElementById("counter");
        const cyclesEl = document.getElementById("cycles");

        let idx = 0;
        let phaseStart = performance.now();
        let cycles = 0;

        function tick(now) {{
            const p = phases[idx];
            const elapsed = (now - phaseStart) / 1000.0;
            if (elapsed >= p.dur) {{
                idx = (idx + 1) % phases.length;
                if (idx === 0) {{
                    cycles += 1;
                    cyclesEl.textContent = "Ciclos completados: " + cycles;
                }}
                phaseStart = now;
                requestAnimationFrame(tick);
                return;
            }}
            const frac = Math.min(1.0, Math.max(0.0, elapsed / p.dur));
            const ease = 0.5 - 0.5 * Math.cos(Math.PI * frac);
            const scale = p.from + (p.to - p.from) * ease;
            const remaining = Math.ceil(p.dur - elapsed);

            orb.style.transform = "scale(" + scale.toFixed(3) + ")";
            orb.style.borderColor = p.color;
            phaseEl.textContent = p.name;
            counterEl.textContent = String(remaining);
            requestAnimationFrame(tick);
        }}
        requestAnimationFrame(tick);
    }})();
    </script>
    """
    components.html(html, height=height)


def breathing_exercise(*, dark_mirror: bool = True, focused: bool = False) -> None:
    """
    Acción voluntaria: guía de respiración (siempre opcional y reversible).
    En modo Diseño A se muestra como tarjeta discreta desplegable;
    en modo Diseño B puede abrirse a pantalla enfocada con salida en un clic.
    """
    state_key = "breathing_active"
    if state_key not in st.session_state:
        st.session_state[state_key] = False

    if focused:
        top_l, top_r = st.columns([3, 1])
        with top_l:
            st.subheader("Ejercicio voluntario de respiración guiada")
            st.caption("Acción opcional de autocuidado · puedes salir en cualquier momento.")
        with top_r:
            if st.button("← Volver al panel", use_container_width=True, type="primary"):
                st.session_state[state_key] = False
                st.rerun()

        preset_name = st.selectbox(
            "Ritmo de respiración",
            options=list(BREATHING_PRESETS.keys()),
            index=0,
            key="breathing_preset_focused",
        )
        inhale_s, hold1_s, exhale_s, hold2_s = BREATHING_PRESETS[preset_name]
        _render_breathing_widget(inhale_s, hold1_s, exhale_s, hold2_s, dark_mirror, focused=True)
        return

    # Tarjeta discreta opcional
    with st.container(border=True):
        c1, c2 = st.columns([3, 1.3])
        with c1:
            st.markdown("**Pausa de autocuidado · Respiración guiada**")
            st.caption("Siempre opcional y reversible. No sustituye consejo médico.")
        with c2:
            if not st.session_state[state_key]:
                if st.button("Iniciar ejercicio", use_container_width=True):
                    st.session_state[state_key] = True
                    st.rerun()
            else:
                if st.button("Detener ejercicio", use_container_width=True, type="secondary"):
                    st.session_state[state_key] = False
                    st.rerun()

        if st.session_state[state_key]:
            preset_name = st.selectbox(
                "Elige un ritmo cómodo",
                options=list(BREATHING_PRESETS.keys()),
                index=0,
                key="breathing_preset_inline",
            )
            inhale_s, hold1_s, exhale_s, hold2_s = BREATHING_PRESETS[preset_name]
            _render_breathing_widget(inhale_s, hold1_s, exhale_s, hold2_s, dark_mirror, focused=False)


# ---------------------------------------------------------------------------
# Carga de datos (CSV / Vídeo) y captura en vivo por webcam
# ---------------------------------------------------------------------------

def _load_offline_session(
    source: dict[str, Any], cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame | None, str]:
    """Devuelve (rpm_df, signal_df_or_None, label_info) para fuentes no-webcam."""
    src_type = source["type"]

    if src_type == SOURCE_RPM_CSV:
        if source.get("uploaded") is not None:
            rpm_df = pd.read_csv(source["uploaded"])
            label = source["uploaded"].name
        elif source.get("path") is not None:
            rpm_df = pd.read_csv(source["path"])
            label = source["path"].name
        else:
            return pd.DataFrame(), None, "Sin fichero seleccionado"
        required = {"t_centro", "rpm", "reliable"}
        missing = required - set(rpm_df.columns)
        if missing:
            st.error(
                f"El fichero `{label}` no cumple el Contrato 2 (faltan columnas: {sorted(missing)})."
            )
            return pd.DataFrame(), None, label
        return rpm_df, None, f"RPM precalculado · {label}"

    if src_type == SOURCE_SIGNAL_CSV:
        if source.get("uploaded") is not None:
            sig_df = pd.read_csv(source["uploaded"])
            label = source["uploaded"].name
        elif source.get("path") is not None:
            sig_df = pd.read_csv(source["path"])
            label = source["path"].name
        else:
            return pd.DataFrame(), None, "Sin fichero seleccionado"

        required = {"t", "s_raw", "roi_valid", "global_motion"}
        missing = required - set(sig_df.columns)
        if missing:
            st.error(
                f"El fichero `{label}` no cumple el Contrato 1 (faltan columnas: {sorted(missing)})."
            )
            return pd.DataFrame(), None, label

        fs = _infer_fs(sig_df, float(cfg["video"]["target_fps"]))
        rpm_df = estimate_signal(sig_df, fs, cfg)
        return rpm_df, sig_df, f"Señal CSV ({fs:.0f} Hz) · {label}"

    if src_type == SOURCE_VIDEO:
        cache_key = None
        tmp_path: Path | None = None
        if source.get("uploaded") is not None:
            up = source["uploaded"]
            cache_key = f"upload:{up.name}:{up.size}"
            if st.session_state.get("_video_cache_key") != cache_key:
                with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as tf:
                    tf.write(up.getvalue())
                    tmp_path = Path(tf.name)
                try:
                    sig_df, backend = _extract_video_signal(tmp_path, cfg)
                finally:
                    tmp_path.unlink(missing_ok=True)
                st.session_state["_video_cache_key"] = cache_key
                st.session_state["_video_cache_sig"] = sig_df
                st.session_state["_video_cache_backend"] = backend
            sig_df = st.session_state["_video_cache_sig"]
            backend = st.session_state["_video_cache_backend"]
            label = up.name
        elif source.get("path") is not None:
            vpath: Path = source["path"]
            cache_key = f"path:{vpath.resolve()}"
            if st.session_state.get("_video_cache_key") != cache_key:
                sig_df, backend = _extract_video_signal(vpath, cfg)
                st.session_state["_video_cache_key"] = cache_key
                st.session_state["_video_cache_sig"] = sig_df
                st.session_state["_video_cache_backend"] = backend
            sig_df = st.session_state["_video_cache_sig"]
            backend = st.session_state["_video_cache_backend"]
            label = vpath.name
        else:
            return pd.DataFrame(), None, "Sube o selecciona un vídeo local"

        fs = _infer_fs(sig_df, float(cfg["video"]["target_fps"]))
        rpm_df = estimate_signal(sig_df, fs, cfg)
        return rpm_df, sig_df, f"Vídeo ({backend}) · {label}"

    return pd.DataFrame(), None, ""


def _render_live_webcam_mirror(source: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Bucle en vivo de espejo inteligente usando webcam sin guardar imagen."""
    if cv2 is None:
        st.error(
            "No se encontró `opencv-python`. Instálalo con `pip install -r requirements.txt` "
            "o cambia la fuente en la barra lateral a un CSV de ejemplo."
        )
        return

    if "webcam_running" not in st.session_state:
        st.session_state["webcam_running"] = False
    if "live_signal_rows" not in st.session_state:
        st.session_state["live_signal_rows"] = []
    if "live_rpm_df" not in st.session_state:
        st.session_state["live_rpm_df"] = pd.DataFrame()
    if "live_backend" not in st.session_state:
        st.session_state["live_backend"] = ""

    c1, c2, c3 = st.columns([1.4, 1.4, 1.2])
    with c1:
        if not st.session_state["webcam_running"]:
            if st.button("▶ Iniciar espejo en vivo", type="primary", use_container_width=True):
                st.session_state["webcam_running"] = True
                st.rerun()
        else:
            if st.button("⏹ Detener captura", type="secondary", use_container_width=True):
                st.session_state["webcam_running"] = False
                st.rerun()
    with c2:
        if st.button("↺ Reiniciar sesión", use_container_width=True):
            st.session_state["live_signal_rows"] = []
            st.session_state["live_rpm_df"] = pd.DataFrame()
            st.rerun()
    with c3:
        backend_txt = st.session_state.get("live_backend") or "Listo para iniciar"
        st.caption(backend_txt)

    rpm_slot = st.empty()
    preview_slot = st.empty()
    st.markdown('<div class="soft-section-title">Evolución de la sesión</div>', unsafe_allow_html=True)
    chart_slot = st.empty()

    band_rpm = (cfg["filter"]["band"][0] * 60.0, cfg["filter"]["band"][1] * 60.0)
    win_len_s = float(cfg["window"]["length_s"])
    target_fps = float(cfg["video"]["target_fps"])

    def _draw_live_snapshot(
        rpm_df: pd.DataFrame, elapsed_s: float, latest_motion: float, roi_ok: bool
    ) -> None:
        with rpm_slot.container():
            if rpm_df.empty:
                pct = min(100, int(round(100.0 * elapsed_s / max(1.0, win_len_s))))
                show_current_rpm(
                    None,
                    False,
                    dark_mirror=True,
                    buffering_text=(
                        f"Capturando señal respiratoria ({elapsed_s:.0f} / {win_len_s:.0f} s · {pct}%). "
                        "Permanece frente al espejo con respiración natural."
                    ),
                )
            else:
                last = rpm_df.iloc[-1]
                reason = None
                if not bool(last["reliable"]):
                    if not roi_ok:
                        reason = "No se localizan claramente hombros/tórax en este momento."
                    elif latest_motion > cfg["quality"]["max_global_motion"]:
                        reason = "Movimiento corporal detectado; esperando a que te quedes quieto."
                    else:
                        reason = "Señal respiratoria poco clara (SNR bajo o inestable)."
                show_current_rpm(
                    float(last["rpm"]),
                    bool(last["reliable"]),
                    dark_mirror=True,
                    reason=reason,
                    t_label=f"t = {float(last['t_centro']):.0f} s",
                )

        with chart_slot.container():
            if not rpm_df.empty:
                show_evolution(rpm_df, dark_mirror=True, band_rpm=band_rpm)
            else:
                st.caption("La curva aparecerá automáticamente al completarse la primera ventana.")

    # Si no está capturando ahora mismo, mostramos el último estado guardado
    if not st.session_state["webcam_running"]:
        rows = st.session_state["live_signal_rows"]
        elapsed = (rows[-1]["t"] - rows[0]["t"]) if len(rows) >= 2 else 0.0
        _draw_live_snapshot(st.session_state["live_rpm_df"], elapsed, 0.0, True)
        return

    cap = cv2.VideoCapture(int(source.get("camera_index", 0)))
    if not cap.isOpened():
        st.session_state["webcam_running"] = False
        st.error(
            "No se pudo acceder a la webcam. Comprueba los permisos o prueba otro índice de cámara."
        )
        return

    extractor = _LiveSignalExtractor(cfg)
    rows: list[dict[str, float | int]] = st.session_state["live_signal_rows"]
    t_offset = (rows[-1]["t"] + 1.0 / target_fps) if rows else 0.0
    t0 = time.monotonic()
    last_ui_update = 0.0
    frame_period = 1.0 / target_fps

    try:
        while st.session_state["webcam_running"]:
            loop_start = time.monotonic()
            ok, frame = cap.read()
            if not ok:
                st.warning("Se interrumpió la lectura de la webcam.")
                break

            t_now = t_offset + (time.monotonic() - t0)
            row, roi = extractor.step(frame, t_now)
            rows.append(row)
            st.session_state["live_backend"] = extractor.backend_label

            # Conservamos un máximo razonable (5 min de señal 1-D, nunca imágenes)
            max_rows = int(300 * target_fps)
            if len(rows) > max_rows:
                del rows[: len(rows) - max_rows]

            now_mono = time.monotonic()
            if (now_mono - last_ui_update) >= 0.6:
                last_ui_update = now_mono
                raw_df = pd.DataFrame(rows)
                elapsed_s = float(raw_df["t"].iloc[-1] - raw_df["t"].iloc[0]) if len(raw_df) >= 2 else 0.0

                rpm_df = st.session_state["live_rpm_df"]
                if elapsed_s >= win_len_s:
                    uniform_df = _resample_signal_df(raw_df, target_fps)
                    try:
                        rpm_df = estimate_signal(uniform_df, target_fps, cfg)
                        st.session_state["live_rpm_df"] = rpm_df
                    except ValueError:
                        pass

                _draw_live_snapshot(
                    rpm_df,
                    elapsed_s,
                    float(row["global_motion"]),
                    bool(row["roi_valid"]),
                )

                if source.get("show_preview", False):
                    vis = cv2.flip(frame.copy(), 1)
                    if roi is not None:
                        h_f, w_f = vis.shape[:2]
                        x1, y1, x2, y2 = roi
                        # Espejamos también las coordenadas de ROI para la vista previa
                        mx1, mx2 = w_f - x2, w_f - x1
                        color = (56, 189, 248) if row["roi_valid"] else (245, 158, 11)
                        cv2.rectangle(vis, (mx1, y1), (mx2, y2), color[::-1], 2)
                    vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                    preview_slot.image(
                        vis_rgb,
                        caption="Guía temporal de encuadre (no se almacena ningún frame)",
                        width=380,
                    )
                else:
                    preview_slot.empty()

            sleep_s = frame_period - (time.monotonic() - loop_start)
            if sleep_s > 0.002:
                time.sleep(sleep_s)
    finally:
        cap.release()
        extractor.close()


# ---------------------------------------------------------------------------
# Vista 1 · Espejo Ambiental Minimalista
# ---------------------------------------------------------------------------

def _render_mirror_live_view(selection: dict[str, Any]) -> None:
    cfg = selection["cfg"]
    source = selection["source"]
    band_rpm = (cfg["filter"]["band"][0] * 60.0, cfg["filter"]["band"][1] * 60.0)

    _inject_styles(dark_mirror=True)
    _render_header("Espejo en vivo")

    if source["type"] == SOURCE_WEBCAM:
        _render_live_webcam_mirror(source, cfg)
    else:
        rpm_df, _, info_label = _load_offline_session(source, cfg)
        st.caption(f"Fuente activa: {info_label}")

        if rpm_df.empty:
            show_current_rpm(
                None,
                False,
                dark_mirror=True,
                buffering_text="Selecciona un fichero válido o una señal de al menos una ventana completa.",
            )
        else:
            last = rpm_df.iloc[-1]
            show_current_rpm(
                float(last["rpm"]),
                bool(last["reliable"]),
                dark_mirror=True,
                t_label=f"última ventana · t = {float(last['t_centro']):.0f} s",
            )
            st.markdown('<div class="soft-section-title">Evolución reciente</div>', unsafe_allow_html=True)
            show_evolution(rpm_df, dark_mirror=True, band_rpm=band_rpm)

    st.markdown("")
    breathing_exercise(dark_mirror=True, focused=False)


# ---------------------------------------------------------------------------
# Vista 2 · Sesión Interactiva con Línea de Tiempo
# ---------------------------------------------------------------------------

def _render_timeline_session_view(selection: dict[str, Any]) -> None:
    cfg = selection["cfg"]
    source = selection["source"]
    band_rpm = (cfg["filter"]["band"][0] * 60.0, cfg["filter"]["band"][1] * 60.0)

    _inject_styles(dark_mirror=False)
    _render_header("Sesión interactiva")

    # Estado enfocado del ejercicio de respiración guiada (reversible en un clic)
    if st.session_state.get("breathing_active", False):
        breathing_exercise(dark_mirror=False, focused=True)
        return

    if source["type"] == SOURCE_WEBCAM:
        st.info(
            "La fuente **Webcam en vivo** está pensada para el modo **Espejo en vivo**. "
            "Cambia de modo en la barra lateral o elige un CSV/vídeo para usar la línea de tiempo."
        )
        return

    rpm_df, _, info_label = _load_offline_session(source, cfg)
    if rpm_df.empty:
        st.warning(
            "No hay ventanas estimadas para esta fuente. Comprueba que el fichero existe "
            "y tiene al menos la duración de una ventana (`window.length_s`)."
        )
        return

    rpm_df = rpm_df.sort_values("t_centro").reset_index(drop=True)
    times = [float(x) for x in rpm_df["t_centro"].tolist()]

    # Resetear índice si cambia la longitud de la sesión
    if "timeline_idx" not in st.session_state or st.session_state["timeline_idx"] >= len(times):
        st.session_state["timeline_idx"] = 0
    if "timeline_playing" not in st.session_state:
        st.session_state["timeline_playing"] = False

    # Barra superior de flujo temporal + acceso a respiración guiada
    ctrl_1, ctrl_2, ctrl_3, ctrl_4 = st.columns([1.1, 1.0, 2.4, 1.5])
    with ctrl_1:
        if not st.session_state["timeline_playing"]:
            if st.button("▶ Reproducir", type="primary", use_container_width=True):
                if st.session_state["timeline_idx"] >= len(times) - 1:
                    st.session_state["timeline_idx"] = 0
                st.session_state["timeline_playing"] = True
                st.rerun()
        else:
            if st.button("⏸ Pausar", use_container_width=True):
                st.session_state["timeline_playing"] = False
                st.rerun()
    with ctrl_2:
        if st.button("⏮ Reiniciar", use_container_width=True):
            st.session_state["timeline_idx"] = 0
            st.session_state["timeline_playing"] = False
            st.rerun()
    with ctrl_3:
        speed = st.select_slider(
            "Velocidad de demo",
            options=["0.5x", "1x", "2x"],
            value="1x",
            label_visibility="collapsed",
        )
    with ctrl_4:
        if st.button("Respiración guiada", use_container_width=True):
            st.session_state["timeline_playing"] = False
            st.session_state["breathing_active"] = True
            st.rerun()

    # Slider de instante temporal
    if len(times) > 1:
        idx = st.select_slider(
            f"Línea de tiempo de la sesión ({info_label})",
            options=list(range(len(times))),
            value=int(st.session_state["timeline_idx"]),
            format_func=lambda i: f"t = {times[i]:.0f} s",
        )
        st.session_state["timeline_idx"] = int(idx)
    else:
        idx = 0

    current_row = rpm_df.iloc[idx]
    current_t = float(current_row["t_centro"])
    so_far = rpm_df.iloc[: idx + 1]
    n_total = len(so_far)
    n_ok = int(so_far["reliable"].sum())

    # Lectura actual + resumen de fiabilidad acumulada
    col_main, col_side = st.columns([2.2, 1.0])
    with col_main:
        show_current_rpm(
            float(current_row["rpm"]),
            bool(current_row["reliable"]),
            dark_mirror=False,
            t_label=f"t = {current_t:.0f} s",
        )
    with col_side:
        st.metric(
            "Ventanas fiables hasta ahora",
            f"{n_ok} / {n_total}",
            delta=f"{(100.0 * n_ok / n_total):.0f} % útiles",
            delta_color="off",
        )
        if "snr_db" in current_row and np.isfinite(current_row["snr_db"]):
            st.caption(f"SNR de ventana: `{float(current_row['snr_db']):.1f} dB`")

    st.subheader("Evolución acumulada")
    show_evolution(rpm_df, current_t=current_t, dark_mirror=False, band_rpm=band_rpm)

    # Detalle opcional respetando la regla de abstención (no muestra rpm descartadas)
    with st.expander("Registro de ventanas hasta el instante actual"):
        table = so_far.copy()
        table["rpm_mostrada"] = table.apply(
            lambda r: f"{float(r['rpm']):.2f} rpm" if int(r["reliable"]) == 1 else "Medida poco fiable",
            axis=1,
        )
        table["estado"] = table["reliable"].map({1: "Fiable", 0: "Descartada (abstención)"})
        cols_show = ["t_centro", "rpm_mostrada", "estado"]
        if "snr_db" in table.columns:
            cols_show.insert(2, "snr_db")
        st.dataframe(
            table[cols_show].rename(
                columns={
                    "t_centro": "t_centro (s)",
                    "rpm_mostrada": "Frecuencia",
                    "snr_db": "SNR (dB)",
                    "estado": "Estado",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    # Avance automático suave si está en reproducción
    if st.session_state["timeline_playing"]:
        if idx < len(times) - 1:
            delay = {"0.5x": 1.8, "1x": 1.1, "2x": 0.55}[speed]
            time.sleep(delay)
            st.session_state["timeline_idx"] = idx + 1
            st.rerun()
        else:
            st.session_state["timeline_playing"] = False
            st.rerun()


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = load_config()
    st.set_page_config(
        page_title="Espejo · Respiración",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    selection = sidebar(cfg)
    if selection["mode"] == MODE_MIRROR_LIVE:
        _render_mirror_live_view(selection)
    else:
        _render_timeline_session_view(selection)


if __name__ == "__main__":
    main()
