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
   auditar el pipeline; ese archivo no se versiona ni se publica. El mapa
   es deterministico (ver `_ids_en_orden`): con data.db y este codigo se
   puede regenerar, asi que para una anonimizacion irreversible hay que
   borrarlo junto con data.db.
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


def _ids_en_orden() -> tuple[list[str], list[str]]:
    """Los id_lector a seudonimizar, en un orden DETERMINISTA y compatible con
    los seudonimos con los que corrieron todos los resultados.

    Primero los de `lectores`, en el orden de la tabla (el de data.db): es
    exactamente como se genero el mapa original (reconstruido el 2026-09-21:
    coinciden 11.345 de 11.345). Despues, ordenados, los que aparecen en otras
    tablas pero no en `lectores`: los 733 autores de las 1.218 criticas que
    nunca entraron a `lectores` (no estan en ninguna tabla de interacciones,
    asi que ningun modelo las usa). Hay que incluirlos igual: si el mapa se
    arma solo desde `lectores`, esas filas quedan sin seudonimo (NaN).

    Por que importa el orden: el evaluador deriva los negativos de cada lector
    de un hash de su id, asi que otros seudonimos dan otra muestra de
    negativos. Medido con la misma semilla, solo renombrar mueve el NDCG@10
    sampleado +0,0064 (Popularidad) y -0,0031 (CF). La version anterior de
    esta funcion ordenaba alfabeticamente la union de todas las tablas y,
    corrida desde cero, no reproducia NINGUNO de los seudonimos publicados."""
    lectores = pd.read_parquet(PROCESSED_DIR / "lectores.parquet", columns=["id_lector"])
    primeros = list(dict.fromkeys(lectores["id_lector"].dropna().astype(str)))
    resto: set[str] = set()
    for nombre in TABLAS_CON_LECTOR:
        p = PROCESSED_DIR / f"{nombre}.parquet"
        if p.exists():
            d = pd.read_parquet(p, columns=["id_lector"])
            resto.update(d["id_lector"].dropna().astype(str).unique())
    return primeros, sorted(resto - set(primeros))


def _es_seudonimo(i) -> bool:
    return str(i).startswith("L") and str(i)[1:].isdigit()


def main(seed: int = 42) -> None:
    primeros, resto = _ids_en_orden()
    ids = primeros + resto
    seudo = [i for i in ids if _es_seudonimo(i)]
    if len(seudo) == len(ids):
        print("Los datos ya estan seudonimizados; no hay nada que hacer.")
        return
    # 2026-09-21: estado MIXTO -- algunas tablas seudonimizadas y otras no.
    # Pasa si se re-corre `preprocessing` (que reescribe las tablas base desde
    # data.db, con los nombres de usuario reales) sin regenerar los splits.
    # Antes el script seguia de largo y armaba un mapa NUEVO sobre la union:
    # "L123" y "usuario-de-ejemplo" -- la misma persona -- recibian seudonimos
    # distintos, los joins entre tablas se rompian en silencio y el mapa
    # original se sobreescribia. Ahora falla y dice que hacer.
    if seudo:
        raise RuntimeError(
            f"Estado mixto: {len(seudo)} id_lector ya seudonimizados y "
            f"{len(ids) - len(seudo)} sin seudonimizar. Seudonimizar asi asignaria "
            "identidades distintas a la misma persona en tablas distintas. "
            "Regenerar la cadena desde el principio, en el orden del README: "
            "preprocessing -> splitting -> anonimizar -> embeddings -> splitting --comunes."
        )

    rng = np.random.default_rng(seed)
    orden = rng.permutation(len(primeros))  # el numero no revela el orden original
    mapa = {viejo: f"L{orden[i]}" for i, viejo in enumerate(primeros)}
    orden_resto = rng.permutation(len(resto))
    mapa.update({viejo: f"L{len(primeros) + orden_resto[i]}" for i, viejo in enumerate(resto)})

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
    import argparse

    # No tiene opciones: argparse esta para que --help (o una opcion
    # desconocida) corte antes de escribir.
    argparse.ArgumentParser(
        description="Seudonimiza id_lector en data/processed/ (sobreescribe; "
        "si ya esta seudonimizado no hace nada).").parse_args()
    main()
