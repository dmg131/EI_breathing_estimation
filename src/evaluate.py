"""
B7 · Evaluación experimental.

Compara las rpm estimadas con la señal de respiración de referencia del dataset:
  - MAE / RMSE por escenario (reposo · habla · movimiento)
  - comparación frente al método base (cfg['evaluation']['baseline'])
  - efecto de la regla de abstención: % de ventanas descartadas y MAE con/sin descarte
  - figuras para el póster: evolución temporal, Bland-Altman, barras por escenario

Salida: tablas y figuras en results/
"""

from . import load_config


def reference_rpm(ref_signal, fs, cfg):
    """rpm de referencia por ventana, con el mismo ventaneo que la estimación."""
    raise NotImplementedError


def metrics(y_true, y_pred):
    """MAE, RMSE, sesgo y correlación en rpm."""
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
