#!/usr/bin/env python3
"""
Descarga el dataset MPSC-RR en data/mpsc-rr/.

Solo usa la librería estándar de Python: no hace falta instalar nada.
Colócalo en la raíz del repo y ejecútalo:

    python download_dataset.py            # descarga a <repo>/data/mpsc-rr
    python download_dataset.py /otra/ruta # o a la ruta que le pases

Vuelve a ejecutarlo si se corta: salta lo que ya esté bajado.
Dataset: https://huggingface.co/datasets/justchugh/MPSC-RR  (licencia CC BY 4.0)
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = "justchugh/MPSC-RR"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"

# Vistas a descargar. El servicio simula un espejo, así que solo interesa 'front'.
# Pon VIEWS = [] para bajar el dataset completo (las 4 vistas, ~5,5 GB).
VIEWS = ["front"]

# Destino: data/mpsc-rr junto al script, salvo que se pase otra ruta como argumento.
DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data" / "mpsc-rr"


def download(url, out):
    """Descarga url a out mostrando el progreso. Escribe a .part y renombra al final."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "mpsc-rr-downloader"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)        # 1 MB
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {done // 1048576}/{total // 1048576} MB "
                      f"({100 * done / total:4.1f}%)", end="", flush=True)
        if total:
            print()
    tmp.rename(out)


def fetch(rel_path):
    """Descarga rel_path (relativo al repo) a DEST/rel_path, saltándolo si ya existe."""
    out = DEST / rel_path
    if out.is_file() and out.stat().st_size > 0:
        print(f"  ya está: {rel_path}")
        return True
    print(f"  bajando: {rel_path}")
    for intento in range(1, 4):
        try:
            download(f"{BASE}/{rel_path}", out)
            return True
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"    reintento {intento}/3 ({e})")
    print(f"    ERROR: no se pudo descargar {rel_path}", file=sys.stderr)
    return False


def main():
    print(f"Destino: {DEST}\n")

    # metadata.json es imprescindible: lista los vídeos y su vista.
    for f in ("metadata.json", "file_mapping.txt", "README.md"):
        fetch(f)

    meta = json.loads((DEST / "metadata.json").read_text(encoding="utf-8"))
    views = {v.lower() for v in VIEWS} if VIEWS else None
    videos = [v for v in meta["videos"].values()
              if views is None or str(v.get("view_position", "")).lower() in views]

    print(f"\n{len(videos)} vídeos a descargar (vistas: {VIEWS or 'todas'})\n")
    fallos = 0
    for i, v in enumerate(videos, 1):
        print(f"[{i}/{len(videos)}] {v['video_id']}")
        if not fetch(f"dataset/{v['filename']}"):   # los vídeos viven en dataset/
            fallos += 1

    print(f"\nListo: {len(videos) - fallos}/{len(videos)} vídeos en {DEST}")
    if fallos:
        print(f"{fallos} fallidos: vuelve a ejecutar el script para reintentarlos.",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
