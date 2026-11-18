"""Estimación de la frecuencia respiratoria por vídeo (Trabajo 2 · Entornos Inteligentes)."""

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str = "config.yaml") -> dict:
    """Carga config.yaml. Único punto de entrada a los parámetros del pipeline."""
    with open(ROOT / path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
