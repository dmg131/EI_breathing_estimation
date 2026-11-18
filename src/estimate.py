"""
B4-B5 · Señal cruda -> frecuencia respiratoria por ventana.

B4 Preprocesado: detrend, filtro paso-banda 0,1-0,5 Hz y ventaneo deslizante.
B5 Estimación + calidad: FFT -> frecuencia dominante en banda -> rpm, junto a un
   indicador de fiabilidad que permite ABSTENERSE en lugar de dar una medida mala.

Salida: un CSV por vídeo en results/rpm/ con columnas
        [t_centro, rpm, snr_db, reliable]
"""

from . import load_config


# --- B4 ---------------------------------------------------------------------

def bandpass(x, fs, band, order):
    """Filtro Butterworth paso-banda (filtfilt, fase cero)."""
    raise NotImplementedError


def sliding_windows(x, fs, length_s, overlap):
    """Genera (t_centro, segmento) con el solape indicado."""
    raise NotImplementedError


# --- B5 ---------------------------------------------------------------------

def dominant_frequency(segment, fs, band):
    """Frecuencia dominante en banda por FFT. Devuelve Hz."""
    raise NotImplementedError


def band_snr(segment, fs, band):
    """SNR en dB: energía en el pico respiratorio frente al resto de la banda."""
    raise NotImplementedError


def is_reliable(snr_db, roi_valid_ratio, motion, cfg):
    """Regla de abstención: compara los indicadores con los umbrales de cfg['quality']."""
    raise NotImplementedError


def estimate_signal(df, fs, cfg):
    """Encadena B4-B5 sobre la señal de un vídeo y devuelve el DataFrame de rpm."""
    raise NotImplementedError


def main():
    cfg = load_config()
    # TODO: leer cfg["paths"]["signals"] y escribir cfg["paths"]["rpm"]
    raise NotImplementedError


if __name__ == "__main__":
    main()
