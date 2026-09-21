"""Fusiona las tablas PARCIALES en sus tablas completas (2026-09-21).

Cuando cambia la config de algunos modelos, solo hace falta re-correr sus
filas: `01_tabla_maestra.py --modelos ...` y `09_metricas_completas.py
--modelos ...` escriben `<tabla>_parcial.csv` y nunca pisan la completa. Este
script reemplaza en `<tabla>.csv` las filas de los modelos que trae el parcial
(por `clave` si la tabla la tiene, si no por `modelo`), conserva el resto y
borra el parcial ya fusionado.

Es valido porque las filas que no se re-corren salen del mismo codigo y la
misma config: la tabla fusionada es la que daria una corrida completa, salvo el
ruido entre corridas de los modelos neuronales (~0,003).

Uso:  python experimentos/22_fusionar_parciales.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config_final import dir_resultados


def fusionar(parcial: Path) -> None:
    completa = parcial.with_name(parcial.name.replace("_parcial", ""))
    if not completa.exists():
        raise FileNotFoundError(f"no existe la tabla completa {completa.name}")
    base, nuevo = pd.read_csv(completa), pd.read_csv(parcial)
    clave = "clave" if "clave" in base.columns and "clave" in nuevo.columns else "modelo"
    faltan = set(nuevo[clave]) - set(base[clave])
    if faltan:
        raise ValueError(f"{parcial.name}: filas que no existen en {completa.name}: {faltan}")
    if list(nuevo.columns) != list(base.columns):
        raise ValueError(f"{parcial.name}: columnas distintas a las de {completa.name}")
    orden = list(base[clave])
    fusion = pd.concat([base[~base[clave].isin(nuevo[clave])], nuevo])
    fusion = fusion.set_index(clave).loc[orden].reset_index()[base.columns]
    fusion.to_csv(completa, index=False)
    parcial.unlink()
    print(f"  {completa.name}: reemplazadas {sorted(nuevo[clave])}")


def main():
    parciales = sorted(dir_resultados().glob("*_parcial.csv"))
    if not parciales:
        print("no hay tablas parciales para fusionar")
    for p in parciales:
        fusionar(p)


if __name__ == "__main__":
    main()
