"""
B1-B3 · Vídeo -> señal respiratoria cruda.

B1 Ingesta: lee el vídeo a FPS fijo y carga la señal de referencia del dataset.
B2 ROI + seguimiento: localiza hombros/tórax con MediaPipe y define una ROI estable.
B3 Señal de movimiento: convierte la ROI en una serie temporal 1-D.

Salida: un CSV por vídeo en results/signals/ con columnas
        [t, s_raw, roi_valid, global_motion]
"""

from . import load_config


# --- B1 ---------------------------------------------------------------------

def read_video(path, target_fps):
    """Devuelve los frames del vídeo remuestreados a target_fps."""
    raise NotImplementedError


def read_reference(path):
    """Carga la señal de respiración de referencia y su fs (COHFACE: .hdf5)."""
    raise NotImplementedError


# --- B2 ---------------------------------------------------------------------

def detect_roi(frame, cfg):
    """Devuelve el rectángulo de ROI (tórax/hombros) y si la detección es válida."""
    raise NotImplementedError


# --- B3 ---------------------------------------------------------------------

def roi_to_signal(roi_frames, method):
    """ROI por frame -> señal 1-D ('optical_flow' o 'mean_intensity')."""
    raise NotImplementedError


def global_motion(frames):
    """Magnitud de movimiento global, para el indicador de calidad (B5)."""
    raise NotImplementedError


def process_video(video_path, cfg):
    """Encadena B1-B3 sobre un vídeo y devuelve el DataFrame de la señal."""
    raise NotImplementedError


def main():
    cfg = load_config()
    # TODO: recorrer los vídeos de cfg["paths"]["dataset"] y guardar en cfg["paths"]["signals"]
    raise NotImplementedError


if __name__ == "__main__":
    main()
