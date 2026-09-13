"""Seudonimizacion del dataset de lectores (Ley 25.326 de Proteccion de
Datos Personales, Argentina).

El scraping de quelibroleo.com trae datos personales de lectores reales:
`id_lector` es el nombre de usuario (identificatorio directo) y la tabla
`lectores` guarda ademas nombre, ciudad de residencia y fecha de nacimiento.
Ninguno de esos campos lo usan los modelos -- solo se usa `id_lector` como
clave opaca -- asi que se pueden reemplazar sin costo experimental.

Que hace este script:
1. Reemplaza cada `id_lector` por `L<n>` mediante un mapa aleatorio. El mapa
   se guarda APARTE (`_mapa_lectores_NO_PUBLICAR.parquet`) para poder
   auditar el pipeline; ese archivo no se versiona ni se publica. Si se
   quiere anonimizacion irreversible, basta con borrarlo.
2. Elimina `nombre`, `vive_en` y `nacimiento` de la tabla `lectores`.
   Se conserva `genero` (categorico, no identificatorio por si solo) y los
   conteos, que son los unicos campos con valor descriptivo para el Cap. 3.
3. Reescribe todas las tablas que referencian lectores.

Advertencia que corresponde dejar asentada en la tesis: esto es
SEUDONIMIZACION, no anonimizacion perfecta. Los patrones de puntuacion
pueden re-identificar a un usuario si se cruzan con otra fuente (Narayanan &
Shmatikov, 2008, sobre el Netflix Prize). Por eso el dataset crudo no se
publica; se publica el codigo de scraping y las tablas seudonimizadas.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
CAMPOS_PERSONALES = ["nombre", "vive_en", "nacimiento"]
TABLAS_CON_LECTOR = [
    "interacciones",
    "interacciones_test",
    "criticas",
    "train",
    "test",
    "train_tune",
    "validation",
    "train_comun",
    "test_comun",
    "train_tune_comun",
    "validation_comun",
]


def _todos_los_ids() -> list[str]:
    """Union de los id_lector de TODAS las tablas, no solo de `lectores`.

    `criticas` tiene 1.218 lectores que nunca entraron a `lectores` (se los
    vio solo via una critica, ver el bug de huerfanos en resultados.md). Si
    el mapa se arma unicamente desde `lectores`, esas filas quedan sin
    seudonimo (NaN) y se rompe el emparejamiento por par (lector, libro) que
    usa el filtro anti-fuga de las criticas."""
    ids: set[str] = set()
    for nombre in ["lectores", *TABLAS_CON_LECTOR]:
        p = PROCESSED_DIR / f"{nombre}.parquet"
        if p.exists():
            d = pd.read_parquet(p, columns=["id_lector"])
            ids.update(d["id_lector"].dropna().astype(str).unique())
    return sorted(ids)


def main(seed: int = 42) -> None:
    ids = _todos_los_ids()
    if all(str(i).startswith("L") and str(i)[1:].isdigit() for i in ids):
        print("Los datos ya estan seudonimizados; no hay nada que hacer.")
        return

    rng = np.random.default_rng(seed)
    orden = rng.permutation(len(ids))  # el numero no revela el orden original
    mapa = {viejo: f"L{orden[i]}" for i, viejo in enumerate(ids)}

    lectores = pd.read_parquet(PROCESSED_DIR / "lectores.parquet")

    pd.DataFrame({"id_lector_original": list(mapa), "id_lector": list(mapa.values())}).to_parquet(
        PROCESSED_DIR / "_mapa_lectores_NO_PUBLICAR.parquet", index=False
    )
    print(f"Mapa de {len(mapa)} lectores guardado (NO versionar ni publicar)")

    lectores["id_lector"] = lectores["id_lector"].astype(str).map(mapa)
    quitados = [c for c in CAMPOS_PERSONALES if c in lectores.columns]
    lectores = lectores.drop(columns=quitados)
    lectores.to_parquet(PROCESSED_DIR / "lectores.parquet", index=False)
    print(f"lectores.parquet: campos eliminados {quitados}; columnas finales {list(lectores.columns)}")

    for nombre in TABLAS_CON_LECTOR:
        p = PROCESSED_DIR / f"{nombre}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p)
        if "id_lector" not in d.columns:
            continue
        antes = d["id_lector"].nunique()
        d["id_lector"] = d["id_lector"].astype(str).map(mapa)
        sin_mapear = d["id_lector"].isna().sum()
        d.to_parquet(p, index=False)
        print(f"  {nombre:22s} {len(d):7d} filas, {antes} lectores -> seudonimizados"
              + (f"  AVISO: {sin_mapear} sin mapear" if sin_mapear else ""))

    print("\nListo. Recordar: es SEUDONIMIZACION -- ver docstring del modulo.")


if __name__ == "__main__":
    main()
