"""Robustez temporal: el patron se replica en otra ventana? (2026-09-16)

Todos los resultados del capitulo salen de UNA ventana temporal: entrenar hasta
2024 y evaluar en 2025+. La pregunta obvia de un jurado es si lo observado es un
hallazgo o una particularidad de ese corte -- 2025 pudo ser un ano raro, o los
878 lectores que siguieron activos pueden no ser representativos.

Este script repite la comparacion central sobre una ventana INDEPENDIENTE:
entrenar hasta 2023 y evaluar en 2024. Si CF, Two-Tower y router mantienen el
mismo patron relativo (Two-Tower arriba en cold-start, CF arriba en warm, router
arriba en agregado), el resultado se sostiene fuera de su ventana original.

Detalles del protocolo, para que la comparacion sea legitima:
  - Se aplica el MISMO filtro del protocolo comun (libros con embedding de
    resumen) que usan los splits principales, via construir_splits_comunes.
  - La config de los modelos sale de config_final SIN re-tunear. Re-tunear para
    esta ventana seria hacer trampa al reves: la pregunta es si la config
    elegida para la ventana original TRANSFIERE, no si existe alguna config que
    funcione en 2024.
  - `criticas_variant` es irrelevante con la config final (`content_source=
    resumen` no carga criticas). Si alguna vez se corre con `ambos`, habria que
    construir un agregado de criticas con pares en train<=2023.

Uso:  python -u experimentos/12_robustez_temporal.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config_final import crear_modelo
from src.data.splitting import robustness_split
from src.evaluation.evaluator import evaluate
from src.models.router import RouterRecommender

SEEDS = [42, 1, 2]
PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
SALIDA = Path(__file__).resolve().parents[1] / "resultados"


def main():
    interacciones = pd.read_parquet(PROCESSED / "interacciones.parquet")
    train, test = robustness_split(interacciones, train_hasta_anio=2023, test_anios=(2024, 2024))

    # mismo filtro del protocolo comun que los splits principales
    con_emb = set(pd.read_parquet(PROCESSED / "embeddings_resumen_index.parquet")["id_libro"])
    train = train[train["id_libro"].isin(con_emb)].reset_index(drop=True)
    test = test[test["id_libro"].isin(con_emb)].reset_index(drop=True)
    universo = pd.read_parquet(PROCESSED / "universo.parquet")["id_libro"].tolist()

    libros_train = set(train["id_libro"])
    cold = (~test["id_libro"].isin(libros_train)).mean()
    print("VENTANA DE ROBUSTEZ -- train<=2023 / test=2024", flush=True)
    print("  train={:,} filas, {:,} lectores, {:,} libros".format(
        len(train), train.id_lector.nunique(), train.id_libro.nunique()), flush=True)
    print("  test ={:,} filas, {:,} lectores, {:,} libros | cold-start de item: {:.1%}".format(
        len(test), test.id_lector.nunique(), test.id_libro.nunique(), cold), flush=True)
    print("  (ventana principal, de referencia: train 457.290 / test 17.867, cold 23,7%)\n",
          flush=True)

    filas = []
    for seed in SEEDS:
        t0 = time.time()
        cf = crear_modelo("cf_classic", seed=seed)
        cf.fit(train)
        tt = crear_modelo("two_tower", seed=seed)
        tt.fit(train)
        ro = RouterRecommender(umbral=10, seed=seed, cf=cf, tt=tt)
        ro.fit(train)

        r = {n: evaluate(m, test, universo, train=train, seed=seed)
             for n, m in [("cf", cf), ("tt", tt), ("ro", ro)]}
        nd = {n: np.array(v["_ndcg_por_usuario"]) for n, v in r.items()}

        fila = {"seed": seed}
        for n in ("cf", "tt", "ro"):
            fila["ndcg_" + n] = r[n]["ndcg@10"]
            fila["recall_" + n] = r[n]["recall@10"]
            fila["cold_" + n] = r[n].get("hitrate@10_cold", np.nan)
            fila["warm_" + n] = r[n].get("hitrate@10_warm", np.nan)
        fila["p_tt_vs_cf"] = float(wilcoxon(nd["tt"], nd["cf"]).pvalue)
        fila["p_ro_vs_cf"] = float(wilcoxon(nd["ro"], nd["cf"]).pvalue)
        fila["p_ro_vs_tt"] = float(wilcoxon(nd["ro"], nd["tt"]).pvalue)
        filas.append(fila)

        print("  seed {:<3d} ndcg  CF={:.4f} TT={:.4f} RO={:.4f} | cold CF={:.4f} TT={:.4f} "
              "| warm CF={:.4f} TT={:.4f}  ({:.0f}s)".format(
                  seed, fila["ndcg_cf"], fila["ndcg_tt"], fila["ndcg_ro"],
                  fila["cold_cf"], fila["cold_tt"], fila["warm_cf"], fila["warm_tt"],
                  time.time() - t0), flush=True)
        pd.DataFrame(filas).to_csv(SALIDA / "robustez_temporal.csv", index=False)

    d = pd.DataFrame(filas)
    print("\n" + "=" * 74)
    print("RESUMEN ventana 2024 ({} seeds)\n".format(len(d)))
    print("  {:12s} {:>9s} {:>9s} {:>9s} {:>9s}".format("modelo", "ndcg", "recall", "cold", "warm"))
    for n, etq in [("cf", "CF clasico"), ("tt", "Two-Tower"), ("ro", "ROUTER")]:
        print("  {:12s} {:9.4f} {:9.4f} {:9.4f} {:9.4f}".format(
            etq, d["ndcg_" + n].mean(), d["recall_" + n].mean(),
            d["cold_" + n].mean(), d["warm_" + n].mean()))

    print("\n  CONTRASTE con la ventana principal (train<=2024 / test 2025+):")
    ref = {"cf": (0.5756, 0.0017, 0.3005), "tt": (0.6080, 0.1995, 0.2596),
           "ro": (0.6177, 0.1549, 0.2743)}
    print("  {:12s} {:>22s} {:>22s}".format("", "ndcg (2024 | principal)", "cold (2024 | principal)"))
    for n, etq in [("cf", "CF clasico"), ("tt", "Two-Tower"), ("ro", "ROUTER")]:
        print("  {:12s} {:>10.4f} | {:<10.4f} {:>10.4f} | {:<10.4f}".format(
            etq, d["ndcg_" + n].mean(), ref[n][0], d["cold_" + n].mean(), ref[n][1]))

    print("\n  Patron cualitativo (lo que tiene que replicarse):")
    chequeos = [
        ("Two-Tower supera a CF en cold-start", d["cold_tt"].mean() > d["cold_cf"].mean()),
        ("CF supera al Two-Tower en warm-start", d["warm_cf"].mean() > d["warm_tt"].mean()),
        ("Two-Tower supera a CF en NDCG", d["ndcg_tt"].mean() > d["ndcg_cf"].mean()),
        ("el router supera a CF en NDCG", d["ndcg_ro"].mean() > d["ndcg_cf"].mean()),
    ]
    for texto, ok in chequeos:
        print("    [{}] {}".format("REPLICA" if ok else "NO REPLICA", texto))
    print("\n  seeds con Wilcoxon por usuario p<0.05:  TT vs CF {}/{}   RO vs CF {}/{}   "
          "RO vs TT {}/{}".format(
              (d.p_tt_vs_cf < 0.05).sum(), len(d), (d.p_ro_vs_cf < 0.05).sum(), len(d),
              (d.p_ro_vs_tt < 0.05).sum(), len(d)))
    print("\nGuardado en {}/robustez_temporal.csv".format(SALIDA))


if __name__ == "__main__":
    main()
