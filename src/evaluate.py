"""
B7 · Evaluación experimental.

Compara las rpm estimadas con la señal de respiración de referencia del dataset:
  - MAE / RMSE por escenario (reposo · habla · movimiento)
  - comparación frente al método base (cfg['evaluation']['baseline'])
  - efecto de la regla de abstención: % de ventanas descartadas y MAE con/sin descarte
  - figuras para el póster: evolución temporal, Bland-Altman, barras por escenario

Salida: tablas y figuras en results/
"""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
import math

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src import ROOT, load_config
else:
    from . import ROOT, load_config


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
    if reliable.isna().any():
        raise ValueError("reliable debe contener True/False (o 1/0) en todas las ventanas")
    if pd.api.types.is_bool_dtype(reliable):
        return reliable.to_numpy(dtype=bool)
    vals = pd.to_numeric(reliable, errors="raise")
    if not vals.isin([0, 1]).all():
        raise ValueError("reliable debe contener True/False o 0/1 en todas las ventanas")
    return vals.to_numpy(dtype=bool)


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

    if "rpm_base" in inputs.columns and np.isfinite(inputs["rpm_base"].to_numpy(dtype=float)).any():
        rpm_base = inputs["rpm_base"].to_numpy(dtype=float)
    else:
        ref = train["rpm_ref"].to_numpy(dtype=float)
        ref = ref[np.isfinite(ref)]
        if ref.size == 0:
            raise ValueError("El entrenamiento no contiene referencias válidas")
        if baseline != "train_median":
            print(
                f"[evaluate] aviso: método base {baseline!r} sin columna 'rpm_base'; "
                "se usa la mediana del entrenamiento como respaldo."
            )
        rpm_base = np.median(ref)

    return pd.DataFrame(
        {
            "rpm_pred": inputs["rpm"].to_numpy(dtype=float),
            "rpm_base": rpm_base,
            "reliable": _accepted_windows(inputs),
        },
        index=inputs.index,
    )


def _resolve_path(raw_path):
    """Resuelve una ruta relativa probando primero el directorio actual y luego ROOT."""
    p = Path(raw_path)
    if p.is_absolute() or p.exists():
        return p
    candidate = ROOT / p
    return candidate if candidate.exists() else p


def _read_estimated_csv(path: Path, recording_id: str | None = None) -> pd.DataFrame:
    """Lee un CSV de RPM estimados (Contrato 2: t_centro, rpm, reliable)."""
    estimates = pd.read_csv(
        path,
        usecols=["t_centro", "rpm", "reliable"],
        dtype={"t_centro": float, "rpm": float},
    )
    estimates["reliable"] = _accepted_windows(estimates)
    estimates["recording_id"] = recording_id or path.stem
    return estimates


def _breath_times_to_window_rpm(
    breath_times: np.ndarray, t_centros: np.ndarray, length_s: float
) -> np.ndarray:
    """Convierte marcas temporales de respiraciones (time_s) a rpm_ref por ventana."""
    times = np.sort(breath_times[np.isfinite(breath_times)])
    half = 0.5 * float(length_s)
    out = []
    for tc in t_centros:
        in_win = times[(times >= tc - half) & (times <= tc + half)]
        if in_win.size >= 2 and (in_win[-1] - in_win[0]) > 0:
            out.append(60.0 * (in_win.size - 1) / float(in_win[-1] - in_win[0]))
        else:
            out.append(np.nan)
    return np.asarray(out, dtype=float)


def _load_reference_for_single_recording(
    ref_path: Path, estimates: pd.DataFrame, cfg: dict
) -> pd.DataFrame:
    """
    Carga el fichero de referencia/anotación para una grabación concreta.
    Soporta:
      1. Tabla agregada de referencia por ventana (subject, recording_id, scenario, t_centro, rpm_ref).
      2. CSV individual por ventana (t_centro, rpm_ref o rpm).
      3. CSV de anotaciones por instante de respiración (time_s / breath_id, time_s).
    """
    rec_id = str(estimates["recording_id"].iloc[0])
    default_subject = rec_id.split("_")[0]
    raw_ref = pd.read_csv(ref_path)
    cols = set(raw_ref.columns)

    # Caso 1: tabla agregada por ventana con recording_id
    if {"recording_id", "t_centro", "rpm_ref"}.issubset(cols):
        sub = raw_ref[raw_ref["recording_id"].astype(str) == rec_id].copy()
        if sub.empty and raw_ref["recording_id"].nunique() == 1:
            sub = raw_ref.copy()
            sub["recording_id"] = rec_id
        if sub.empty:
            raise ValueError(
                f"No se encontró recording_id={rec_id!r} en el fichero de referencia {ref_path}"
            )
        if "subject" not in sub.columns:
            sub["subject"] = default_subject
        if "scenario" not in sub.columns:
            sub["scenario"] = "default"
        sub["subject"] = sub["subject"].astype(str)
        sub["recording_id"] = sub["recording_id"].astype(str)
        sub["t_centro"] = pd.to_numeric(sub["t_centro"], errors="coerce")
        sub["rpm_ref"] = pd.to_numeric(sub["rpm_ref"], errors="coerce")
        return sub[["subject", "recording_id", "scenario", "t_centro", "rpm_ref"]]

    # Caso 2: CSV individual por ventana (t_centro + rpm_ref o rpm)
    if "t_centro" in cols and ("rpm_ref" in cols or "rpm" in cols):
        rpm_col = "rpm_ref" if "rpm_ref" in cols else "rpm"
        sub = pd.DataFrame({
            "subject": raw_ref["subject"].astype(str) if "subject" in cols else default_subject,
            "recording_id": rec_id,
            "scenario": raw_ref["scenario"] if "scenario" in cols else "default",
            "t_centro": pd.to_numeric(raw_ref["t_centro"], errors="coerce"),
            "rpm_ref": pd.to_numeric(raw_ref[rpm_col], errors="coerce"),
        })
        return sub

    # Caso 3: CSV de anotaciones crudas con instantes de respiración (time_s)
    if "time_s" in cols:
        length_s = float(cfg["window"]["length_s"])
        t_centros = estimates["t_centro"].to_numpy(dtype=float)
        rpm_ref = _breath_times_to_window_rpm(
            pd.to_numeric(raw_ref["time_s"], errors="coerce").to_numpy(dtype=float),
            t_centros,
            length_s,
        )
        return pd.DataFrame({
            "subject": default_subject,
            "recording_id": rec_id,
            "scenario": "default",
            "t_centro": t_centros,
            "rpm_ref": rpm_ref,
        })

    raise ValueError(
        f"Formato de referencia no reconocido en {ref_path}. "
        f"Columnas encontradas: {list(raw_ref.columns)}"
    )


def load_windows(cfg, rpm_path=None, ref_path=None):
    """
    Alinea las estimaciones y referencias por grabación y centro de ventana.

    - Si rpm_path es un archivo CSV individual, evalúa solo esa grabación frente a ref_path.
    - Si rpm_path es un directorio (o None -> cfg['paths']['rpm']), carga únicamente las
      grabaciones cuyo CSV de RPM estimado exista en ese directorio, omitiendo las que falten.
    """
    paths = cfg.get("paths", {})
    rpm_target = _resolve_path(rpm_path) if rpm_path else _resolve_path(paths.get("rpm", "results/rpm"))
    default_ref = paths.get("reference_windows", ROOT / "results" / "referencias_por_ventana.csv")
    ref_target = _resolve_path(ref_path) if ref_path else _resolve_path(default_ref)

    if not ref_target.exists():
        raise FileNotFoundError(f"No se encontró la ruta de referencia/anotación: {ref_target}")

    keys = ["recording_id", "t_centro"]

    # Modo archivo individual de RPM estimado
    if rpm_target.is_file():
        estimates = _read_estimated_csv(rpm_target)
        ref_file = (ref_target / rpm_target.name) if ref_target.is_dir() else ref_target
        if not ref_file.is_file():
            raise FileNotFoundError(f"No se encontró el fichero de referencia: {ref_file}")
        ref = _load_reference_for_single_recording(ref_file, estimates, cfg)
        windows = ref.merge(
            estimates,
            on=keys,
            how="inner",
            validate="one_to_one",
        )
        if windows.empty:
            raise ValueError(
                f"No coincidió ninguna ventana (t_centro) entre {rpm_target.name} y {ref_file.name}."
            )
        return windows

    # Modo directorio: evaluar solo las grabaciones que ya tienen RPM estimado
    if not rpm_target.is_dir():
        raise FileNotFoundError(f"No se encontró la ruta de RPM estimados: {rpm_target}")

    # Subcaso: ref_target también es un directorio con un CSV anotado por grabación
    if ref_target.is_dir():
        paired = []
        available_ids = []
        for est_path in sorted(rpm_target.glob("*.csv")):
            ann_path = ref_target / est_path.name
            if not ann_path.is_file():
                continue
            estimates = _read_estimated_csv(est_path)
            ref_sub = _load_reference_for_single_recording(ann_path, estimates, cfg)
            merged = ref_sub.merge(estimates, on=keys, how="inner", validate="one_to_one")
            if not merged.empty:
                paired.append(merged)
                available_ids.append(est_path.stem)
        if not paired:
            raise FileNotFoundError(
                f"No se encontraron pares coincidentes entre {rpm_target} y {ref_target}."
            )
        print(f"[evaluate] cargadas {len(available_ids)} grabaciones: {', '.join(available_ids)}")
        return pd.concat(paired, ignore_index=True)

    ref = pd.read_csv(
        ref_target,
        usecols=["subject", "recording_id", "scenario", "t_centro", "rpm_ref"],
        dtype={"subject": str, "recording_id": str, "t_centro": float, "rpm_ref": float},
    )
    if ref.empty or ref[keys].isna().any().any():
        raise ValueError("Faltan grabaciones o tiempos en la tabla de referencia")

    recordings = []
    available_ids = []
    missing_ids = []

    for recording_id in ref["recording_id"].unique():
        path = rpm_target / f"{recording_id}.csv"
        if not path.is_file():
            missing_ids.append(recording_id)
            continue
        recordings.append(_read_estimated_csv(path, recording_id=recording_id))
        available_ids.append(recording_id)

    if missing_ids:
        print(
            f"[evaluate] omitidas {len(missing_ids)} grabaciones sin RPM estimado en {rpm_target}: "
            f"{', '.join(missing_ids)}"
        )
    if not recordings:
        raise FileNotFoundError(
            f"No hay ningún CSV de RPM estimado en {rpm_target} que coincida con {ref_target}."
        )

    print(
        f"[evaluate] cargadas {len(available_ids)}/{ref['recording_id'].nunique()} grabaciones: "
        f"{', '.join(available_ids)}"
    )

    ref_available = ref[ref["recording_id"].isin(available_ids)].copy()
    windows = ref_available.merge(
        pd.concat(recordings, ignore_index=True),
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = windows["_merge"] != "both"
    if unmatched.any():
        n_unmatched = int(unmatched.sum())
        print(
            f"[evaluate] aviso: se descartaron {n_unmatched} ventanas sin pareja exacta en t_centro."
        )
        windows = windows.loc[~unmatched].copy()

    if windows.empty:
        raise ValueError("No quedó ninguna ventana emparejada tras la alineación.")

    return windows.drop(columns="_merge")


def parse_args(argv=None):
    """Argumentos CLI opcionales para rutas de RPM estimado, RPM anotado y salida."""
    parser = argparse.ArgumentParser(
        description="B7 · Evaluación experimental de frecuencia respiratoria."
    )
    parser.add_argument(
        "rpm_pos",
        nargs="?",
        default=None,
        help="Ruta opcional al archivo CSV o directorio de RPM estimados.",
    )
    parser.add_argument(
        "ref_pos",
        nargs="?",
        default=None,
        help="Ruta opcional al archivo CSV de RPM anotados / referencia.",
    )
    parser.add_argument(
        "--rpm",
        "--estimated",
        dest="rpm",
        default=None,
        help="Ruta al archivo CSV o directorio de RPM estimados (por defecto cfg['paths']['rpm']).",
    )
    parser.add_argument(
        "--ref",
        "--annotated",
        dest="ref",
        default=None,
        help="Ruta al archivo CSV de RPM anotados o tabla de referencias por ventana.",
    )
    parser.add_argument(
        "--out",
        dest="out",
        default=None,
        help="Directorio de salida para tablas y figuras (por defecto cfg['paths']['figures']).",
    )
    args = parser.parse_args(argv)
    args.rpm_path = args.rpm or args.rpm_pos
    args.ref_path = args.ref or args.ref_pos
    return args


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config()
    df = load_windows(cfg, rpm_path=args.rpm_path, ref_path=args.ref_path).reset_index(drop=True)

    subjects = df["subject"]
    if subjects.isna().any():
        raise ValueError("Falta el identificador de sujeto ('subject') en alguna ventana")

    output_cols = ["rpm_pred", "rpm_base", "reliable"]

    if subjects.nunique() >= 2:
        folds = []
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
    else:
        print(
            "[evaluate] solo hay 1 sujeto disponible: se evalúa directamente sin partición Leave-One-Subject-Out."
        )
        results = df.copy()
        results["rpm_pred"] = results["rpm"].to_numpy(dtype=float)
        if "rpm_base" not in results.columns:
            results["rpm_base"] = np.nan
        results["reliable"] = _accepted_windows(results)

    default_out = cfg.get("out_dir") or (ROOT / cfg.get("paths", {}).get("figures", "results"))
    out = Path(args.out) if args.out else Path(default_out)
    out.mkdir(parents=True, exist_ok=True)

    results.to_csv(out / "predicciones.csv", index=False)
    by_scenario = metrics_by_scenario(results, cfg)
    by_scenario.to_csv(out / "por_escenario.csv", index=False)
    comparison = compare_with_baseline(results, cfg)
    comparison.to_csv(out / "comparacion.csv", index=False)
    abstention = abstention_analysis(results, cfg)
    abstention.to_csv(out / "abstencion.csv", header=["valor"])

    plot_bland_altman(results, out / "bland_altman.png")

    # Si hay varias grabaciones por sujeto, se dibuja cada una por separado.
    keys = ["subject", "recording_id"] if "recording_id" in results else ["subject"]
    for i, (_, recording) in enumerate(results.groupby(keys, sort=False), start=1):
        plot_evolution(recording, out / f"evolucion_{i:03d}.png")

    print(
        f"[evaluate] resultados guardados en {out} | "
        f"MAE sin filtrar: {abstention['mae_sin_filtrar']:.2f} rpm | "
        f"MAE aceptadas: {abstention['mae_aceptadas']:.2f} rpm "
        f"(descartes: {abstention['descartes_pct']:.1f}%)"
    )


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