"""Pruebas para mejorar el hibrido conmutado (2026-11-08).

Idea: en la Tabla 4.11, la fusion de percentiles tiene el mayor acierto en los
libros con historial y la conmutacion es la que conserva los libros nuevos. El
modo "mixto" de RouterRecommender junta las dos: Two-Tower solo en los libros
con hasta `umbral` interacciones y, en el resto, el promedio de los percentiles
de ALS y del Two-Tower con peso `peso_cf` para ALS.

Se prueba con el Two-Tower vigente, con el ponderado por nota lineal (la
variante mas prometedora del experimento 40) y con una ponderacion mas fuerte,
cuadratica, para ver tambien el efecto combinado. Validacion, tres semillas, todos los hibridos sobre los mismos
candidatos; referencia: el hibrido conmutado vigente (switch, umbral 10).
El generador global de Keras se reinicia antes de cada Two-Tower (ver
experimento 40).

Uso:  python -u experimentos/41_mejoras_hibrido.py
Salida: resultados/mejoras_hibrido.csv
"""

import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config_final import cargar_datos, crear_modelo, dir_resultados
from src.evaluation.evaluator import evaluate
from src.models.router import RouterRecommender

# reusa del experimento 40 el reinicio del generador de Keras, Multi y metricas
_spec = importlib.util.spec_from_file_location("e40", Path(__file__).resolve().parent / "40_mejoras_two_tower.py")
e40 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e40)

SEEDS = [42, 1, 2]
TWO_TOWERS = {"TT vigente": {}, "TT peso lineal": {"peso_nota": "lineal"},
              "TT peso cuadratico": {"peso_nota": "cuadratico"}}
HIBRIDOS = [  # (nombre, modo, umbral, peso_cf)
    ("conmutado u10", "switch", 10, 0.5),
    ("mixto u10 pALS 0,3", "mixto", 10, 0.3),
    ("mixto u10 pALS 0,5", "mixto", 10, 0.5),
    ("mixto u10 pALS 0,7", "mixto", 10, 0.7),
    ("mixto u0 pALS 0,5", "mixto", 0, 0.5),
    ("mixto u30 pALS 0,5", "mixto", 30, 0.5),
]
REFERENCIA = "Híbrido conmutado u10 + TT vigente"


def main():
    t0 = time.time()
    train, val, universo = cargar_datos(split="validation", comun=True)
    train_libros = set(train["id_libro"])
    filas = []
    for seed in SEEDS:
        cf = crear_modelo("cf_classic", seed=seed, entrenar_svd=False)
        cf.fit(train)
        modelos = {"ALS": cf}
        for nombre_tt, extra in TWO_TOWERS.items():
            e40.reiniciar_generador_keras()
            tt = crear_modelo("two_tower", seed=seed, criticas_variant="tune", **extra)
            tt.fit(train)
            modelos[nombre_tt] = tt
            for nombre_h, modo, umbral, peso in HIBRIDOS:
                ro = RouterRecommender(umbral=umbral, modo=modo, peso_cf=peso, seed=seed, cf=cf, tt=tt)
                ro.fit(train)
                modelos[f"Híbrido {nombre_h} + {nombre_tt}"] = ro
        multi = e40.Multi(modelos)
        evaluate(multi, val, universo, train=train, seed=seed)
        nds = {}
        for nombre, rk in multi.rankings.items():
            nd, rc, fr, ca, _ = e40.metricas(rk, val, train_libros)
            nds[nombre] = nd
            filas.append({"seed": seed, "modelo": nombre, "ndcg@10": nd.mean(), "recall@10": rc.mean(),
                          "hit@10_frio": fr, "hit@10_calido": ca})
        ref = nds[REFERENCIA]
        for f in filas:
            if f["seed"] == seed:
                nd = nds[f["modelo"]]
                f["dif_vs_referencia"] = nd.mean() - ref.mean()
                f["p_vs_referencia"] = float(wilcoxon(nd, ref).pvalue) if not np.allclose(nd, ref) else np.nan
        print(f"  seed {seed} lista ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(filas).to_csv(dir_resultados() / "mejoras_hibrido.csv", index=False)

    d = pd.DataFrame(filas)
    print("\nMedia de 3 semillas (dif contra el hibrido vigente; semillas con mejora / con p<0,05):")
    for nombre, g in d.groupby("modelo", sort=False):
        print(f"  {nombre:46s} NDCG {g['ndcg@10'].mean():.4f}  dif {g['dif_vs_referencia'].mean():+.4f}  "
              f"mejora {int((g['dif_vs_referencia'] > 0).sum())}/3  p<0,05 {int((g['p_vs_referencia'] < 0.05).sum())}/3  "
              f"frio {g['hit@10_frio'].mean():.4f}  calido {g['hit@10_calido'].mean():.4f}")
    print(f"\n({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
