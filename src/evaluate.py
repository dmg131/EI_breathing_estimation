"""
B7 · Evaluación experimental.

Compara las rpm estimadas con la señal de respiración de referencia del dataset:
  - MAE / RMSE por escenario (reposo · habla · movimiento)
  - comparación frente al método base (cfg['evaluation']['baseline'])
  - efecto de la regla de abstención: % de ventanas descartadas y MAE con/sin descarte
  - figuras para el póster: evolución temporal, Bland-Altman, barras por escenario

Salida: tablas y figuras en results/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
import math
from . import load_config


def reference_rpm(ref_signal, fs, cfg):
    """rpm de referencia por ventana, con el mismo ventaneo que la estimación."""
    """Devuelve la RPM media de referencia por ventana completa."""
    rpm = np.asarray(ref_signal, dtype=float)
    if rpm.ndim != 1:
        raise ValueError("ref_signal debe ser un vector de RPM")

    n = cfg["window_samples"]
    hop = cfg["hop_samples"]
    if n <= 0 or hop <= 0:
        raise ValueError("La longitud y el salto deben ser positivos")

    resultado = []
    for inicio in range(0, len(rpm) - n + 1, hop):
        ventana = rpm[inicio:inicio + n]
        validas = ventana[np.isfinite(ventana)]
        resultado.append(validas.mean() if validas.size else np.nan)

    return np.asarray(resultado, dtype=float)


def metrics(y_true, y_pred):
    """Calcula MAE, RMSE, sesgo y correlación sobre pares finitos."""
    ref = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)

    if ref.ndim != 1 or pred.ndim != 1 or ref.shape != pred.shape:
        raise ValueError("Referencia y predicción deben ser vectores del mismo tamaño")

    valid = np.isfinite(ref) & np.isfinite(pred)
    ref, pred = ref[valid], pred[valid]

    if ref.size == 0:
        return dict(n=0, mae=np.nan, rmse=np.nan, sesgo=np.nan, corr=np.nan)

    error = pred - ref
    corr = np.nan
    if ref.size >= 2 and np.ptp(ref) > 0 and np.ptp(pred) > 0:
        corr = float(np.corrcoef(ref, pred)[0, 1])

    return {
        "n": ref.size,
        "mae": np.mean(np.abs(error)),
        "rmse": np.sqrt(np.mean(error ** 2)),
        "sesgo": np.mean(error),
        "corr": corr,
    }


def metrics_by_scenario(df, cfg):
    """Métricas del método propuesto para cada escenario."""
    rows = []
    for scenario, group in df.groupby("scenario", dropna=False, sort=False):
        scores = metrics(group["rpm_ref"], group["rpm_pred"])
        rows.append({"scenario": scenario, **scores})

    return pd.DataFrame(rows, columns=["scenario", "n", "mae", "rmse", "sesgo", "corr"])


def compare_with_baseline(df, cfg):
    """Compara ambos métodos en las ventanas donde los dos tienen estimación."""
    cols = ["rpm_ref", "rpm_pred", "rpm_base"]
    common = np.isfinite(df[cols].to_numpy(dtype=float)).all(axis=1)
    paired = df.loc[common]

    return pd.DataFrame([
        {"metodo": "propuesto", **metrics(paired["rpm_ref"], paired["rpm_pred"])},
        {"metodo": "base", **metrics(paired["rpm_ref"], paired["rpm_base"])},
    ])


def _accepted_windows(df):
    reliable = df["reliable"]
    if not pd.api.types.is_bool_dtype(reliable) or reliable.isna().any():
        raise ValueError("reliable debe contener True o False en todas las ventanas")
    return reliable.to_numpy(dtype=bool)


def abstention_analysis(df, cfg):
    """MAE antes y después del descarte y porcentaje de ventanas descartadas."""
    accepted = _accepted_windows(df)
    all_scores = metrics(df["rpm_ref"], df["rpm_pred"])
    kept = df.loc[accepted]
    kept_scores = metrics(kept["rpm_ref"], kept["rpm_pred"])

    return pd.Series({
        "ventanas_totales": len(df),
        "ventanas_descartadas": int((~accepted).sum()),
        "descartes_pct": 100 * (~accepted).mean() if len(df) else np.nan,
        "n_mae_sin_filtrar": all_scores["n"],
        "mae_sin_filtrar": all_scores["mae"],
        "n_mae_aceptadas": kept_scores["n"],
        "mae_aceptadas": kept_scores["mae"],
    })


def plot_bland_altman(df, out_path):
    """Dibuja el sesgo y los límites de acuerdo antes del descarte."""
    ref = df["rpm_ref"].to_numpy(dtype=float)
    pred = df["rpm_pred"].to_numpy(dtype=float)
    valid = np.isfinite(ref) & np.isfinite(pred)

    ref, pred = ref[valid], pred[valid]
    media = (pred + ref) / 2
    diferencia = pred - ref

    fig, ax = plt.subplots(figsize=(7, 4))
    if diferencia.size:
        ax.scatter(media, diferencia, alpha=0.55)
        sesgo = diferencia.mean()
        ax.axhline(sesgo, color="black", label=f"Sesgo: {sesgo:.2f} rpm")

        if diferencia.size >= 2:
            margen = 1.96 * diferencia.std(ddof=1)
            for limite in (sesgo - margen, sesgo + margen):
                ax.axhline(
                    limite, color="tab:red", linestyle="--",
                    label=f"Límite de acuerdo: {limite:.2f} rpm",
                )
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Sin pares válidos", transform=ax.transAxes,
                ha="center", va="center")

    ax.set(
        title="Bland–Altman antes del descarte",
        xlabel="Media de estimación y referencia (rpm)",
        ylabel="Estimación − referencia (rpm)",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_evolution(df, out_path):
    """Dibuja la referencia y las estimaciones de una grabación."""
    data = df.sort_values("t_centro")
    t = data["t_centro"]
    pred = data["rpm_pred"]
    accepted = _accepted_windows(data)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, data["rpm_ref"], color="black", label="Referencia")
    ax.plot(
        t, pred.where(accepted),
        color="tab:blue", marker="o", markersize=3,
        label="Estimación aceptada",
    )
    ax.scatter(
        t[~accepted], pred[~accepted],
        color="tab:red", marker="x", label="Estimación descartada", zorder=3,
    )

    ax.set(xlabel="Tiempo (s)", ylabel="Respiraciones por minuto")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def fit_predict_fold(train, inputs, cfg):
    """Devuelve las predicciones para las ventanas del sujeto de prueba."""
    baseline = cfg["evaluation"]["baseline"]
    if baseline != "train_median":
        raise ValueError(f"Método base sin implementar: {baseline!r}")

    ref = train["rpm_ref"].to_numpy(dtype=float)
    ref = ref[np.isfinite(ref)]
    if ref.size == 0:
        raise ValueError("El entrenamiento no contiene referencias válidas")

    return pd.DataFrame(
        {
            "rpm_pred": inputs["rpm"].to_numpy(dtype=float),
            "rpm_base": np.median(ref),
            "reliable": _accepted_windows(inputs),
        },
        index=inputs.index,
    )


def load_windows(cfg):
    """Alinea las estimaciones y referencias por grabación y centro de ventana."""
    paths = cfg["paths"]
    rpm_dir = Path(paths["rpm"])
    ref = pd.read_csv(
        paths["reference_windows"],
        usecols=["subject", "recording_id", "scenario", "t_centro", "rpm_ref"],
        dtype={"subject": str, "recording_id": str, "t_centro": float,
               "rpm_ref": float},
    )

    keys = ["recording_id", "t_centro"]
    if ref.empty or ref[keys].isna().any().any():
        raise ValueError("Faltan grabaciones o tiempos en la tabla de referencia")

    recordings = []
    for recording_id in ref["recording_id"].unique():
        path = rpm_dir / f"{recording_id}.csv"
        estimates = pd.read_csv(
            path,
            usecols=["t_centro", "rpm", "reliable"],
            dtype={"t_centro": float, "rpm": float, "reliable": "boolean"},
        )
        _accepted_windows(estimates)
        estimates["recording_id"] = recording_id
        recordings.append(estimates)

    windows = ref.merge(
        pd.concat(recordings, ignore_index=True),
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = windows["_merge"] != "both"
    if unmatched.any():
        example = windows.loc[unmatched, keys + ["_merge"]].iloc[0].to_dict()
        raise ValueError(f"Hay ventanas sin pareja. Primer caso: {example}")

    return windows.drop(columns="_merge")



def main():
    cfg = load_config()
    df = load_windows(cfg).reset_index(drop=True)

    subjects = df["subject"]
    if subjects.isna().any() or subjects.nunique() < 2:
        raise ValueError("Se necesitan al menos dos sujetos y un ID en cada ventana")

    folds = []
    output_cols = ["rpm_pred", "rpm_base", "reliable"]
    splitter = LeaveOneGroupOut()

    for train_idx, test_idx in splitter.split(df, groups=subjects):
        train = df.iloc[train_idx].copy()
        test = df.iloc[test_idx].copy()

        # Reservamos la referencia del sujeto de prueba para calcular el error.
        inputs = test.drop(columns=["rpm_ref", "rpm_pred", "rpm_base"], errors="ignore")
        pred = fit_predict_fold(train, inputs, cfg)

        # Cada predicción debe corresponder a una ventana de prueba.
        if not pred.index.is_unique or set(pred.index) != set(test.index):
            raise ValueError("Las predicciones no coinciden con las ventanas de prueba")

        test[output_cols] = pred.loc[test.index, output_cols]
        folds.append(test)

    # Cada ventana tiene ahora una predicción obtenida fuera de entrenamiento.
    results = pd.concat(folds).sort_index()
    out = Path(cfg.get("out_dir", "resultados"))
    out.mkdir(parents=True, exist_ok=True)

    results.to_csv(out / "predicciones.csv", index=False)
    metrics_by_scenario(results, cfg).to_csv(out / "por_escenario.csv", index=False)
    compare_with_baseline(results, cfg).to_csv(out / "comparacion.csv", index=False)
    abstention_analysis(results, cfg).to_csv(out / "abstencion.csv", header=["valor"])

    plot_bland_altman(results, out / "bland_altman.png")

    # Si hay varias grabaciones por sujeto, se dibuja cada una por separado.
    keys = ["subject", "recording_id"] if "recording_id" in results else ["subject"]
    for i, (_, recording) in enumerate(results.groupby(keys, sort=False), start=1):
        plot_evolution(recording, out / f"evolucion_{i:03d}.png")


if __name__ == "__main__":
    main()

'''
def metrics(y_true, y_pred):
    """MAE, RMSE, sesgo y correlación en rpm."""
    if len(y_true) != len(y_pred):
        raise ValueError
    
    mae = sum(list(abs(y_true[i] - y_pred[i]) for i in range(len(y_true)))) / len(y_true)

    rmse = math.sqrt(sum(list((y_pred[i] - y_true[i])**2 for i in range(len(y_true)))) / len(y_true))

    sesgo = 0

    corr = 0

    raise NotImplementedError


def metrics_by_scenario(df, cfg):
    """Tabla de métricas desglosada por escenario de uso."""
    
    raise NotImplementedError


def compare_with_baseline(df, cfg):
    """Tabla método propuesto vs. método base."""

    raise NotImplementedError


def abstention_analysis(df, cfg):
    """MAE con y sin ventanas no fiables, y porcentaje de descartes."""
    raise NotImplementedError


def plot_evolution(df, out_path):
    """Curva de rpm estimada vs. referencia, marcando las ventanas descartadas."""
    raise NotImplementedError


def plot_bland_altman(df, out_path):
    """Acuerdo entre estimación y referencia."""
    raise NotImplementedError


def main():
    cfg = load_config()
    # TODO: validación por sujeto (ningún sujeto en train y test a la vez)
    raise NotImplementedError


if __name__ == "__main__":
    main()
'''