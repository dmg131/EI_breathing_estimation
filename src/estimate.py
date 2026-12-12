"""
B4-B5 · Señal cruda -> frecuencia respiratoria por ventana.

B4 Preprocesado: detrend, filtro paso-banda 0,1-0,5 Hz y ventaneo deslizante.
B5 Estimación + calidad: FFT -> frecuencia dominante en banda -> rpm, junto a un
   indicador de fiabilidad que permite ABSTENERSE en lugar de dar una medida mala.

Salida: un CSV por vídeo en results/rpm/ con columnas
        [t_centro, rpm, snr_db, reliable]
"""

from . import ROOT, load_config
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, detrend


RPM_COLUMNS = ["t_centro", "rpm", "snr_db", "reliable"]


# --- B4 ---------------------------------------------------------------------

def bandpass(x, fs, band, order):
    """Filtro Butterworth paso-banda (sosfiltfilt, fase cero)."""
    x = np.asarray(x, dtype=float)
    low, high = band
    nyq = 0.5 * fs
    if not (0 < low < high < nyq):
        raise ValueError(
            f"Banda inválida {band} para fs={fs} Hz (debe cumplir 0 < low < high < {nyq})."
        )
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def sliding_windows(x, fs, length_s, overlap):
    """Genera (t_centro, segmento) con el solape indicado."""
    x = np.asarray(x)
    if fs <= 0 or length_s <= 0:
        raise ValueError("fs y length_s deben ser positivos.")
    if not (0 <= overlap < 1):
        raise ValueError(f"overlap debe estar en [0, 1), recibido: {overlap}.")

    win_samples = int(round(length_s * fs))
    step_samples = max(1, int(round(win_samples * (1.0 - overlap))))

    if win_samples <= 0 or len(x) < win_samples:
        return

    for start in range(0, len(x) - win_samples + 1, step_samples):
        end = start + win_samples
        t_centro = (start + win_samples / 2.0) / fs
        yield t_centro, x[start:end]


# --- B5 ---------------------------------------------------------------------

def dominant_frequency(segment, fs, band):
    """Frecuencia dominante en banda por FFT (con interpolación parabólica). Devuelve Hz."""
    seg = np.asarray(segment, dtype=float)
    n = len(seg)
    if n < 2:
        raise ValueError("El segmento debe tener al menos 2 muestras.")

    # Hanning. Se pone por precisión, se puede quitar si se quieren los decimales exactos de la FFT.
    seg = seg - np.mean(seg)
    seg = seg * np.hanning(n)

    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    power = np.abs(np.fft.rfft(seg)) ** 2

    low, high = band
    band_idx = np.where((freqs >= low) & (freqs <= high))[0]
    if len(band_idx) == 0:
        raise ValueError(f"No hay bines FFT dentro de la banda {band} para n={n}, fs={fs}.")

    k = band_idx[int(np.argmax(power[band_idx]))]

    delta = 0.0
    if 0 < k < len(power) - 1:
        denom = power[k - 1] - 2.0 * power[k] + power[k + 1]
        if denom < 0:  # vértice cóncavo (máximo local real)
            delta = 0.5 * (power[k - 1] - power[k + 1]) / denom
            delta = float(np.clip(delta, -0.5, 0.5))

    df = fs / n
    f_dom = (k + delta) * df
    return float(np.clip(f_dom, low, high))


def band_snr(segment, fs, band):
    """SNR en dB: potencia media en el pico respiratorio (±1 bin) frente al resto de la banda."""
    seg = np.asarray(segment, dtype=float)
    n = len(seg)
    if n < 2:
        raise ValueError("El segmento debe tener al menos 2 muestras.")

    seg = seg - np.mean(seg)
    seg = seg * np.hanning(n)

    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    power = np.abs(np.fft.rfft(seg)) ** 2

    low, high = band
    band_idx = np.where((freqs >= low) & (freqs <= high))[0]
    if len(band_idx) < 2:
        raise ValueError(f"Se necesitan al menos 2 bines en la banda {band} para calcular SNR.")

    k_local = int(np.argmax(power[band_idx]))
    k_peak = band_idx[k_local]

    # Si hay suficientes bines en la banda, el pico incluye +-1 bin por el lóbulo principal de Hann
    radius = 1 if len(band_idx) > 3 else 0
    is_signal = np.abs(band_idx - k_peak) <= radius

    sig_power = float(np.mean(power[band_idx[is_signal]]))
    noise_power = float(np.mean(power[band_idx[~is_signal]]))

    eps = 1e-12
    return float(10.0 * np.log10(max(sig_power, eps) / max(noise_power, eps)))


def is_reliable(snr_db, roi_valid_ratio, motion, cfg):
    """Regla de abstención: compara los indicadores con los umbrales de cfg['quality']."""
    if not (np.isfinite(snr_db) and np.isfinite(roi_valid_ratio) and np.isfinite(motion)):
        return False

    q = cfg.get("quality", cfg)
    return bool(
        snr_db >= q["min_snr_db"]
        and roi_valid_ratio >= q["min_roi_valid_ratio"]
        and motion <= q["max_global_motion"]
    )


def estimate_signal(df, fs, cfg):
    """Encadena B4-B5 sobre la señal de un vídeo y devuelve el DataFrame de rpm."""
    length_s = cfg["window"]["length_s"]
    overlap = cfg["window"]["overlap"]
    win_samples = int(round(length_s * fs))
    if len(df) < win_samples:
        return pd.DataFrame(columns=RPM_COLUMNS)
    s = df["s_raw"].to_numpy(dtype=float)
    roi_valid = df["roi_valid"].to_numpy(dtype=float)
    motion = df["global_motion"].to_numpy(dtype=float)
    valid_mask = np.isfinite(s) & (roi_valid > 0)
    if np.sum(valid_mask) < 2:
        return pd.DataFrame(columns=RPM_COLUMNS)
    idx = np.arange(len(s))
    s_clean = np.interp(idx, idx[valid_mask], s[valid_mask])
    if cfg["signal"].get("detrend", True):
        s_clean = detrend(s_clean, type="linear")
    band = cfg["filter"]["band"]
    order = cfg["filter"]["order"]
    s_filt = bandpass(s_clean, fs, band, order)
    rows = []
    win_sig = sliding_windows(s_filt, fs, length_s, overlap)
    win_roi = sliding_windows(roi_valid, fs, length_s, overlap)
    win_mot = sliding_windows(motion, fs, length_s, overlap)
    for (t_centro, seg), (_, seg_roi), (_, seg_mot) in zip(win_sig, win_roi, win_mot):
        f_hz = dominant_frequency(seg, fs, band)
        rpm = f_hz * 60.0
        snr_db = band_snr(seg, fs, band)
        roi_valid_ratio = float(np.mean(seg_roi > 0))
        finite_mot = seg_mot[np.isfinite(seg_mot)]
        mean_motion = float(np.mean(finite_mot)) if len(finite_mot) > 0 else np.nan
        reliable = int(is_reliable(snr_db, roi_valid_ratio, mean_motion, cfg))
        rows.append(
            {
                "t_centro": float(t_centro),
                "rpm": float(rpm),
                "snr_db": float(snr_db),
                "reliable": reliable,
            }
        )
    return pd.DataFrame(rows, columns=RPM_COLUMNS)


def main():
    cfg = load_config()
    signals_dir = ROOT / cfg["paths"]["signals"]
    rpm_dir = ROOT / cfg["paths"]["rpm"]
    rpm_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(signals_dir.glob("*.csv"))
    if not csv_files:
        print(f"No se encontraron archivos CSV en {signals_dir}")
        return

    fs = float(cfg["video"]["target_fps"])

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)

        if len(df) >= 2 and "t" in df.columns:
            fs_csv = 1.0 / float(np.median(np.diff(df["t"])))
            if not np.isclose(fs_csv, fs, rtol=0.05):
                print(
                    f"[Aviso] {csv_path.name}: fs en 't' (~{fs_csv:.2f} Hz) "
                    f"difiere de target_fps ({fs} Hz)."
                )

        rpm_df = estimate_signal(df, fs, cfg)
        out_path = rpm_dir / csv_path.name
        rpm_df.to_csv(out_path, index=False, float_format="%.2f")

        n_win = len(rpm_df)
        n_rel = int(rpm_df["reliable"].sum()) if n_win > 0 else 0
        print(f"{csv_path.name} -> {out_path.name} ({n_rel}/{n_win} ventanas fiables)")


if __name__ == "__main__":
    main()
