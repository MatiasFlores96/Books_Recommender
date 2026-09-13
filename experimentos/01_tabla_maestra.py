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

from src.config_final import cargar_datos, crear_modelo
from src.evaluation.evaluator import evaluate

# (nombre en la tabla, clave en config_final, tiene seed de entrenamiento)
MODELOS = [
    ("Popularidad", "popularity", False),
    ("Content-based (resumen)", "content_based", False),
    ("Item-kNN", "item_knn", False),
    ("CF clasico", "cf_classic", True),
    ("Neural CF (regresion)", "neural_cf_regression", True),
    ("Neural CF (ranking)", "neural_cf_ranking", True),
    ("Two-Tower (regresion)", "two_tower_regression", True),
    ("Two-Tower (ranking)", "two_tower", True),
    ("ROUTER", "router", True),
]
METRICAS = ["rmse", "ndcg@10", "recall@10", "hitrate@10_cold", "hitrate@10_warm"]


def main(n_seeds: int) -> None:
    train, test, universo = cargar_datos(split="test", comun=True)
    print(f"Protocolo comun: train={len(train)} test={len(test)} universo={len(universo)}\n")
    seeds = [42, 1, 2, 3, 4][:n_seeds]
    filas = []

    for etiqueta, clave, tiene_seed in MODELOS:
        t0 = time.time()
        corridas = []
        modelo_fijo = None
        for seed in seeds:
            # deterministicos: se fitea una sola vez, solo varia el evaluador
            if tiene_seed or modelo_fijo is None:
                modelo_fijo = crear_modelo(clave, seed=seed)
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
    salida = Path(__file__).resolve().parents[1] / "resultados" / "tabla_maestra.csv"
    salida.parent.mkdir(exist_ok=True)
    df.to_csv(salida, index=False)
    print(f"\nGuardado en {salida}")
    print("\nRecordatorio: RMSE solo es comparable entre modelos de objetivo "
          "`regression`; NDCG/Recall/hit, entre los de `ranking`.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5, help="cuantos seeds (max 5)")
    main(ap.parse_args().seeds)
