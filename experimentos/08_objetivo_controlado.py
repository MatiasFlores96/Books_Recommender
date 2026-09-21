"""Atribucion limpia: cuanto de la brecha regresion-vs-ranking es el OBJETIVO
y cuanto es la arquitectura (2026-09-14).

La tabla maestra muestra Two-Tower regresion NDCG 0.2736 vs ranking 0.6055
(+0.3319) y Neural CF 0.4100 vs 0.5203 (+0.1103). Es tentador leerlo como
"misma arquitectura, solo cambia el objetivo", pero NO es cierto: la variante
de regresion del Two-Tower corre sin `use_autor` ni `use_editorial` (los
categoricos se incorporaron pensando en cold-start de ranking y nunca se le
agregaron a regresion) y con l2=0.001 en vez de 0.0. Entre las dos filas
cambia el objetivo Y la arquitectura.

Este script mide las dos versiones de la comparacion, que responden preguntas
distintas y las dos van al Cap. 6:

  1. "CADA UNO EN SU MEJOR CONFIG" -> la comparacion de la tabla maestra. Es
     la honesta para decir cual conviene desplegar.
  2. "CONTROLADA" -> misma arquitectura exacta (mismos categoricos, mismo l2),
     unico cambio el objetivo. Es la que habilita atribuir la diferencia AL
     OBJETIVO, que es la afirmacion fuerte.

Se corre regresion con los categoricos a l2=0.001 (su valor tuneado) y a
l2=0.0 (el del ranking, para el control estricto). El lado ranking sin
categoricos ya esta medido en 05_features_nuevas ("sin categoricos").

3 seeds, train_tune_comun -> validation_comun. `test` NO se toca.

Uso:  python -u experimentos/08_objetivo_controlado.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import cargar_datos, crear_modelo
from src.evaluation.evaluator import evaluate

SEEDS = [42, 1, 2]

CONFIGS = {
    # --- lado regresion ---
    "reg (config actual, sin cats)":   ("two_tower_regression", {}),
    "reg + cats (l2=0.001)":           ("two_tower_regression",
                                        {"use_autor": True, "use_editorial": True}),
    "reg + cats (l2=0.0, CONTROL)":    ("two_tower_regression",
                                        {"use_autor": True, "use_editorial": True, "l2": 0.0}),
    # --- lado ranking, misma arquitectura que el control ---
    "rank + cats (l2=0.0) = final":    ("two_tower", {}),
}


def main():
    train, val, universo = cargar_datos(split="validation", comun=True)
    print(f"PROTOCOLO COMUN -- train_tune={len(train):,} validation={len(val):,}\n", flush=True)

    filas = []
    for nombre, (clave, ov) in CONFIGS.items():
        print(f"{'='*72}\n{nombre}   [{clave}] {ov}", flush=True)
        for seed in SEEDS:
            t0 = time.time()
            try:
                m = crear_modelo(clave, seed=seed, criticas_variant="tune", **ov)
                m.fit(train)
                r = evaluate(m, val, universo, seed=seed, train=train)
            except Exception as e:
                print(f"  seed {seed}: FALLA {type(e).__name__}: {e}", flush=True)
                continue
            print(f"  seed {seed:<3d} ndcg={r['ndcg@10']:.4f} rmse={r['rmse']:.4f} "
                  f"recall={r['recall@10']:.4f} cold={r.get('hitrate@10_cold', np.nan):.4f}"
                  f"  ({time.time()-t0:.0f}s)", flush=True)
            filas.append({"config": nombre, "seed": seed, "ndcg@10": r["ndcg@10"],
                          "rmse": r["rmse"], "recall@10": r["recall@10"],
                          "hit_cold": r.get("hitrate@10_cold", np.nan)})
        pd.DataFrame(filas).to_csv(
            Path(__file__).resolve().parents[1] / "resultados" / "objetivo_controlado.csv",
            index=False)

    d = pd.DataFrame(filas)
    m = d.groupby("config", sort=False)[["ndcg@10", "rmse", "recall@10", "hit_cold"]].mean().round(4)
    print(f"\n{'='*72}\nRESUMEN ({len(SEEDS)} seeds)\n")
    print(m.to_string())

    try:
        ctrl = m.loc["reg + cats (l2=0.0, CONTROL)", "ndcg@10"]
        rank = m.loc["rank + cats (l2=0.0) = final", "ndcg@10"]
        actual = m.loc["reg (config actual, sin cats)", "ndcg@10"]
        print(f"\nBrecha TOTAL reportada en la tabla (arq. distinta): {rank - actual:+.4f}")
        print(f"Brecha CONTROLADA (misma arq., solo el objetivo):    {rank - ctrl:+.4f}")
        print(f"Atribuible a la arquitectura (categoricos + l2):     {ctrl - actual:+.4f}")
        print(f"\n=> el objetivo explica el {100*(rank-ctrl)/max(rank-actual, 1e-9):.1f}% de la brecha")
    except KeyError:
        print("\n(faltan configs para el desglose)")


if __name__ == "__main__":
    main()
