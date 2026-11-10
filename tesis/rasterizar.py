"""Convierte los graficos SVG de informes/figuras a PNG para la tesis (2026-09-30).

Los graficos de `experimentos/16_graficos.py` son SVG autocontenidos, y Word no
los inserta de forma confiable desde python-docx. Se rasterizan con Microsoft
Edge en modo headless, a escala 2 para que se lean bien impresos.

Uso:  python tesis/rasterizar.py dispersion:figura_4_1_dispersion [cruce:figura_4_2_cruce ...]
      (nombre del SVG en informes/figuras : nombre del PNG de salida)
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

FIGURAS = Path(__file__).resolve().parents[1] / "informes" / "figuras"
EDGE = next(p for p in [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
                        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")] if p.exists())


def rasterizar(svg: Path, png: Path, escala: int = 2) -> None:
    ancho, alto = map(int, re.search(r'viewBox="0 0 (\d+) (\d+)"', svg.read_text(encoding="utf-8")).groups())
    antes = png.stat().st_mtime_ns if png.exists() else None
    # Perfil temporal propio: con el perfil por defecto, Edge puede terminar sin
    # error y sin escribir el PNG (paso en la v10), y quedaba el anterior.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as perfil:
        subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--hide-scrollbars",
                        f"--user-data-dir={perfil}",
                        f"--force-device-scale-factor={escala}", f"--window-size={ancho},{alto}",
                        f"--screenshot={png}", svg.resolve().as_uri()],
                       check=True, capture_output=True, timeout=120)
    if not png.exists() or png.stat().st_mtime_ns == antes:
        raise RuntimeError(f"Edge no escribio {png.name}")
    print(f"{svg.name} -> {png.name}")


if __name__ == "__main__":
    for par in sys.argv[1:]:
        origen, destino = par.split(":")
        rasterizar(FIGURAS / f"{origen}.svg", FIGURAS / f"{destino}.png")
