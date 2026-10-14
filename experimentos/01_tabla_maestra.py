"""Regenera la TABLA MAESTRA de la tesis (resultados.md, "TABLA MAESTRA v5").

Evalua todos los modelos con su config final sobre el test, una sola vez,
con el protocolo comun. Los modelos con seed de entrenamiento (CF,
Neural CF, Two-Tower, Router) se corren con varios seeds y se reporta
media +/- desvio; los deterministicos (Popularidad, Content-based,
item-kNN) se fitean una vez y solo se varia el seed del EVALUADOR, que es
el unico azar que les aplica.

Uso:
    python experimentos/01_tabla_maestra.py            # 5 seeds (~40 min)
    python experimentos/01_tabla_maestra.py --seeds 1  # rapido, para chequear
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import cargar_datos, crear_modelo, dir_resultados
from src.evaluation.evaluator import evaluate

# (nombre en la tabla, clave en config_final, tiene seed de entrenamiento)
MODELOS = [
    ("Aleatorio", "aleatorio", False),
    ("Popularidad", "popularity", False),
    ("Item-kNN", "item_knn", False),
    ("User-kNN", "user_knn", False),
    ("BaselineOnly", "baseline_only", False),
    ("PMF", "pmf", True),
    ("NMF", "nmf", True),
    ("SVD", "svd", True),
    ("CF clasico", "cf_classic", True),
    ("BPR-MF", "bpr_mf", True),
    ("EASE", "ease", False),
    ("Neural CF (regresion)", "neural_cf_regression", True),
    ("Neural CF (ranking)", "neural_cf_ranking", True),
    ("Content-based (resumen)", "content_based", False),
    ("Two-Tower (regresion)", "two_tower_regression", True),
    ("Two-Tower (ranking)", "two_tower", True),
    ("ROUTER", "router", True),
]
METRICAS = ["rmse", "ndcg@10", "recall@10", "hitrate@10_cold", "hitrate@10_warm"]
# Modelos que cargan embeddings de criticas y por lo tanto aceptan
# `criticas_variant`. Sobre validation hay que pedirles la variante "tune"
# (pares en train_tune) para que las resenas del periodo de validacion no
# entren en los vectores -- ver el fix de fuga temporal en content_based.
USAN_CRITICAS = {"content_based", "two_tower", "two_tower_regression"}


def main(n_seeds: int, split: str = "test", solo: list[str] | None = None) -> None:
    # split="validation" (2026-09-17): genera la MISMA tabla sobre
    # train_tune/validation. Sirve para mostrar juntas las dos etapas del
    # protocolo -- donde se eligieron las configuraciones y donde se midio el
    # resultado -- sin ensamblarla a mano a partir de barridos con bases
    # distintas, que es como se arman comparaciones invalidas.
    train, test, universo = cargar_datos(split=split, comun=True)
    print(f"Protocolo comun: train={len(train)} test={len(test)} universo={len(universo)}\n")
    seeds = [42, 1, 2, 3, 4][:n_seeds]
    filas = []

    # `solo` (2026-09-21): corre un subconjunto de filas -- para medir una
    # variante candidata sin re-correr los modelos que no cambian.
    for etiqueta, clave, tiene_seed in [m for m in MODELOS if not solo or m[1] in solo]:
        t0 = time.time()
        corridas = []
        modelo_fijo = None
        for seed in seeds:
            # deterministicos: se fitea una sola vez, solo varia el evaluador
            if tiene_seed or modelo_fijo is None:
                # `criticas_variant` solo lo aceptan los modelos que cargan
                # contenido; pasarselo a Popularidad revienta. Mismo conjunto
                # que usa 03_tuning.py.
                extra = ({"criticas_variant": "tune"}
                         if split == "validation" and clave in USAN_CRITICAS else {})
                modelo_fijo = crear_modelo(clave, seed=seed, **extra)
                modelo_fijo.fit(train)
            r = evaluate(modelo_fijo, test, universo, train=train, seed=seed)
            corridas.append({m: r.get(m, np.nan) for m in METRICAS})
        d = pd.DataFrame(corridas)
        fila = {"modelo": etiqueta, "seeds": len(seeds)}
        for m in METRICAS:
            fila[m] = d[m].mean()
            fila[m + "_sd"] = d[m].std()
        filas.append(fila)
        print(
            f"{etiqueta:26s} "
            + "  ".join(f"{m}={fila[m]:.4f}" for m in METRICAS if not np.isnan(fila[m]))
            + f"  ({time.time() - t0:.0f}s)",
            flush=True,
        )

    df = pd.DataFrame(filas)
    sufijo = "" if split == "test" else f"_{split}"
    if solo:
        sufijo += "_parcial"   # nunca pisa la tabla completa
    salida = dir_resultados() / f"tabla_maestra{sufijo}.csv"
    df.to_csv(salida, index=False)
    print(f"\nGuardado en {salida}")
    print("\nRecordatorio: RMSE solo es comparable entre modelos de objetivo "
          "`regression`; NDCG/Recall/hit, entre los de `ranking`.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5, help="cuantos seeds (max 5)")
    ap.add_argument("--split", default="test", choices=["test", "validation"],
                    help="test = evaluacion final; validation = donde se eligieron las configs")
    ap.add_argument("--modelos", nargs="+", choices=[m[1] for m in MODELOS],
                    help="correr solo estas filas (escribe tabla_maestra*_parcial.csv)")
    a = ap.parse_args()
    main(a.seeds, a.split, a.modelos)
