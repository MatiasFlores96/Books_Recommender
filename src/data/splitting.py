"""Genera los splits temporales (train/test) sobre `interacciones`.

Split principal: train<=2024 / test=2025 (holdout congelado, `interacciones_test`,
`data_test.db` -- no lo toca el refresh de scraping).

Decision de diseno (ver resultados.md, entrada 2026-09-01, "Bug critico:
interacciones ya no es automaticamente train"): el refresh del 2026-08-31
dejo 20.636 filas con fecha 2025/2026 mezcladas en la tabla `interacciones`
(20.794 con los datos finales: 12.944 de 2025 y 7.850 de 2026)
(re-scrape de historiales completos de lectores). Se EXCLUYEN de train y de
test -- en vez de poolearlas con `interacciones_test` -- para no arriesgar
duplicar informacion si coinciden con filas que ya estan en el holdout
congelado, y para preservar el split ya usado en el EDA (Cap. 3).

Excepcion: SI cuentan para definir el universo de candidatos, porque
`preprocessing.build_universe()` usa la tabla `interacciones` completa. Por eso
los 2.819 libros del universo sin historia en train son exactamente los que
alguien leyo despues del corte (ver resultados.md, 2026-09-09, hallazgo 4:
no infla resultados, pero hay que enunciarlo en el protocolo).

Splits de robustez (plan, seccion 6.3.4): distintas ventanas sobre la misma
tabla train (ej. train<=2022/test 2023-24, train<=2023/test 2024) -- se
aplican como validacion de robustez mas adelante, no en paralelo desde el
dia 1.

Split de tuning (2026-09-07, decision con Matt): todo el tuning de
hiperparametros que se habia hecho hasta ahora (CF, Neural CF, Two-Tower)
se eligio mirando directamente las metricas sobre `test` -- data leakage
real, invalida la comparacion final. `tuning_split()` separa un set de
validacion DENTRO de train (reusa la misma ventana que `robustness_split`,
train<=2022 / val=2023-24) para elegir hiperparametros; `test` (2025+) se
usa una sola vez, al final, con el modelo ya reentrenado sobre TODO train
(<=2024) con los hiperparametros ya fijados.
"""

from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

TRAIN_HASTA_ANIO = 2024


def load_train_universe(interacciones: pd.DataFrame) -> pd.DataFrame:
    """Interacciones utilizables para CUALQUIER split de train: excluye
    fecha > TRAIN_HASTA_ANIO (2024) -- ver docstring del modulo."""
    return interacciones[interacciones["fecha"].dt.year <= TRAIN_HASTA_ANIO].copy()


def primary_split(
    interacciones: pd.DataFrame, interacciones_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split principal del plan: train<=2024, test=2025 (holdout congelado)."""
    train = load_train_universe(interacciones)
    return train, interacciones_test.copy()


def robustness_split(
    interacciones: pd.DataFrame, train_hasta_anio: int, test_anios: tuple[int, int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits de robustez (plan, seccion 6.3.4) sobre la misma tabla train,
    ej. robustness_split(interacciones, 2022, (2023, 2024))."""
    universo = load_train_universe(interacciones)
    train = universo[universo["fecha"].dt.year <= train_hasta_anio]
    test = universo[universo["fecha"].dt.year.between(*test_anios)]
    return train.copy(), test.copy()


def tuning_split(interacciones: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split de validacion para elegir hiperparametros -- NUNCA usar `test`
    para esto. train_tune<=2022 / validacion=2023-2024."""
    return robustness_split(interacciones, train_hasta_anio=2022, test_anios=(2023, 2024))


def main():
    interacciones = pd.read_parquet(PROCESSED_DIR / "interacciones.parquet")
    interacciones_test = pd.read_parquet(PROCESSED_DIR / "interacciones_test.parquet")

    n_excluidas = (interacciones["fecha"].dt.year > TRAIN_HASTA_ANIO).sum()
    print(f"Filas excluidas de train por fecha > {TRAIN_HASTA_ANIO}: {n_excluidas}")

    train, test = primary_split(interacciones, interacciones_test)

    print(f"Train: {len(train)} (fecha {train['fecha'].min().date()} - {train['fecha'].max().date()})")
    print(f"Test: {len(test)} (fecha {test['fecha'].min().date()} - {test['fecha'].max().date()})")

    libros_train = set(train["id_libro"])
    libros_test = set(test["id_libro"])
    lectores_train = set(train["id_lector"])
    lectores_test = set(test["id_lector"])
    libros_nuevos = libros_test - libros_train
    lectores_nuevos = lectores_test - lectores_train
    print(f"Cold-start libros en test: {len(libros_nuevos)}/{len(libros_test)} ({len(libros_nuevos)/len(libros_test):.1%})")
    print(f"Cold-start lectores en test: {len(lectores_nuevos)}/{len(lectores_test)} ({len(lectores_nuevos)/len(lectores_test):.1%})")

    train.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    test.to_parquet(PROCESSED_DIR / "test.parquet", index=False)
    print(f"Guardado train.parquet / test.parquet en {PROCESSED_DIR}")

    train_tune, validation = tuning_split(interacciones)
    print(
        f"Train_tune: {len(train_tune)} (<=2022) | Validacion: {len(validation)} (2023-2024) "
        "-- usar SOLO estos dos para elegir hiperparametros, nunca test.parquet"
    )
    train_tune.to_parquet(PROCESSED_DIR / "train_tune.parquet", index=False)
    validation.to_parquet(PROCESSED_DIR / "validation.parquet", index=False)



def construir_splits_comunes(verificar: bool = False) -> None:
    """Genera los `*_comun.parquet` del PROTOCOLO COMUN (2026-09-16).

    Por que existe esta funcion: `config_final.py` la venia referenciando por
    nombre desde el 2026-09-09, pero NO EXISTIA -- los cuatro archivos se habian
    generado con un comando suelto que nunca quedo guardado. O sea que la base
    de datos sobre la que corre absolutamente todo el capitulo de resultados no
    se podia regenerar desde el repositorio. Es el mismo modo de falla que ya
    aparecio con el cache de resumenes, el indice de criticas y la tabla
    maestra, pero en el lugar mas profundo posible.

    El filtro, verificado por ingenieria inversa contra los archivos existentes
    (reproduce los cuatro fila por fila): se conservan las interacciones cuyo
    `id_libro` tiene embedding de `resumen`.

    Por que ese filtro y no otro: es el subconjunto que TODOS los modelos pueden
    representar. Sin el, el Two-Tower y el content-based entrenan sobre menos
    libros que CF (los que no tienen resumen no tienen vector), y la comparacion
    mide en parte esa asimetria en vez de los modelos. Medido en su momento: el
    filtro asimetrico favorecia a los otros modelos (CF -0.0038, NCF -0.0017,
    Popularidad -0.0057 al aplicarles el mismo filtro), asi que igualarlo va en
    contra del modelo propuesto.

    `verificar=True` compara contra los archivos ya existentes en vez de
    sobreescribirlos -- util para confirmar que la funcion reproduce lo que
    genero los resultados publicados.
    """
    idx = pd.read_parquet(PROCESSED_DIR / "embeddings_resumen_index.parquet")
    con_embedding = set(idx["id_libro"])
    print(f"Libros con embedding de resumen: {len(con_embedding)}")

    for nombre in ["train", "test", "train_tune", "validation"]:
        origen = PROCESSED_DIR / f"{nombre}.parquet"
        destino = PROCESSED_DIR / f"{nombre}_comun.parquet"
        d = pd.read_parquet(origen)
        filtrado = d[d["id_libro"].isin(con_embedding)].reset_index(drop=True)
        print(f"  {nombre:11s} {len(d):7d} -> {len(filtrado):7d} "
              f"({100 * len(filtrado) / len(d):.2f}% conservado)")

        if verificar:
            if not destino.exists():
                print(f"    FALTA {destino.name}")
                continue
            actual = pd.read_parquet(destino).reset_index(drop=True)
            # Todas las columnas y dtypes, no solo id_libro: comparar solo el
            # libro no detecta un id_lector distinto (un split seudonimizado
            # contra otro que no lo esta) ni un rating o una fecha cambiados.
            igual = actual.equals(filtrado)
            print(f"    {'coincide con el archivo existente' if igual else '*** NO COINCIDE ***'}")
        else:
            filtrado.to_parquet(destino, index=False)
            print(f"    guardado {destino.name}")


if __name__ == "__main__":
    import argparse

    # argparse y no sys.argv a mano: --help o una opcion desconocida tienen que
    # cortar ANTES de escribir, no caer en main() y regenerar los splits.
    ap = argparse.ArgumentParser(
        description="Sin opciones: regenera train/test/train_tune/validation "
        "desde interacciones (sobreescribe).")
    ap.add_argument("--comunes", action="store_true",
                    help="genera solo los *_comun a partir de los cuatro splits")
    ap.add_argument("--verificar", action="store_true",
                    help="con --comunes: no escribe nada, solo compara")
    args = ap.parse_args()
    if args.verificar and not args.comunes:
        ap.error("--verificar va con --comunes")
    if args.comunes:
        construir_splits_comunes(verificar=args.verificar)
    else:
        main()
