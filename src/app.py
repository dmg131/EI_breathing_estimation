"""
B6 · Panel del servicio (demo de espejo inteligente).

Vista mínima: rpm actual, curva de evolución, aviso cuando la medida no es fiable
y una acción voluntaria (ejercicio de respiración guiada). Ilustra la integración
en el entorno inteligente y la gestión de la incertidumbre.

Fuente: un vídeo del dataset o la webcam. No se almacena imagen, solo la señal.

Ejecución:  streamlit run src/app.py
"""

import streamlit as st

from . import load_config


def sidebar(cfg):
    """Selección de fuente (vídeo / webcam) y parámetros visibles."""
    raise NotImplementedError


def show_current_rpm(rpm, reliable):
    """Valor actual; si no es fiable, muestra 'medida poco fiable' en lugar del número."""
    raise NotImplementedError


def show_evolution(history):
    """Curva de evolución con los tramos descartados marcados."""
    raise NotImplementedError


def breathing_exercise():
    """Acción voluntaria: guía de respiración (siempre opcional y reversible)."""
    raise NotImplementedError


def main():
    cfg = load_config()
    st.set_page_config(page_title="Espejo · Respiración", layout="wide")
    st.title("Frecuencia respiratoria")
    st.caption("Apoyo al autocuidado · no es un diagnóstico")
    # TODO: bucle de captura -> signal_extraction -> estimate -> panel
    raise NotImplementedError


if __name__ == "__main__":
    main()
