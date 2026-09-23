"""Fusiona las tablas PARCIALES en sus tablas completas (2026-09-21).

Cuando cambia la config de algunos modelos, o se suman modelos nuevos, solo
hace falta correr esas filas: `01_tabla_maestra.py --modelos ...` y
`09_metricas_completas.py --modelos ...` escriben `<tabla>_parcial.csv` y nunca
pisan la completa. Este script:
  - REEMPLAZA en `<tabla>.csv` las filas de los modelos que ya estaban,
  - AGREGA las de modelos nuevos,
  - deja la tabla en el orden canonico por familia (el de MODELOS_TABLA_MAESTRA
    para las tablas con `clave`; el de la lista MODELOS de 01 para la maestra),
  - y borra el parcial ya fusionado.

Es valido porque las filas que no se re-corren salen del mismo codigo y la
misma config: la tabla fusionada es la que daria una corrida completa, salvo el
ruido entre corridas de los modelos neuronales (~0,003).

Uso:  python experimentos/22_fusionar_parciales.py
"""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config_final import MODELOS_TABLA_MAESTRA, dir_resultados


def _orden_de_etiquetas() -> list[str]:
    """Etiquetas de la tabla maestra en su orden (lista MODELOS de 01)."""
    ruta = Path(__file__).resolve().parent / "01_tabla_maestra.py"
    spec = importlib.util.spec_from_file_location("tabla_maestra", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return [etiqueta for etiqueta, _, _ in modulo.MODELOS]


def fusionar(parcial: Path) -> None:
    completa = parcial.with_name(parcial.name.replace("_parcial", ""))
    if not completa.exists():
        raise FileNotFoundError(f"no existe la tabla completa {completa.name}")
    base, nuevo = pd.read_csv(completa), pd.read_csv(parcial)
    if list(nuevo.columns) != list(base.columns):
        raise ValueError(f"{parcial.name}: columnas distintas a las de {completa.name}")
    clave = "clave" if "clave" in base.columns else "modelo"
    reemplazadas = sorted(set(nuevo[clave]) & set(base[clave]))
    agregadas = sorted(set(nuevo[clave]) - set(base[clave]))
    fusion = pd.concat([base[~base[clave].isin(nuevo[clave])], nuevo])
    orden = MODELOS_TABLA_MAESTRA if clave == "clave" else _orden_de_etiquetas()
    rango = {m: i for i, m in enumerate(orden)}
    fusion = fusion.sort_values(clave, key=lambda s: s.map(lambda m: rango.get(m, len(rango))),
                                kind="stable").reset_index(drop=True)
    fusion.to_csv(completa, index=False)
    parcial.unlink()
    print(f"  {completa.name}: reemplazadas {reemplazadas} | agregadas {agregadas}")


def main():
    parciales = sorted(dir_resultados().glob("*_parcial.csv"))
    if not parciales:
        print("no hay tablas parciales para fusionar")
    for p in parciales:
        fusionar(p)


if __name__ == "__main__":
    main()
