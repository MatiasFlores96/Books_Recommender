"""Sensibilidad a la definicion de relevancia (2026-11-06).

Por que existe: el Two-Tower se entrena con toda puntuacion como positivo, sin
importar la nota (seccion 3.6), asi que aprende que libros va a leer cada
lector. La pregunta esperable del jurado es si tambien acierta los que le van a
GUSTAR: un libro puntuado con 1 cuenta igual que uno con 10 en el
entrenamiento, y en el acierto, el Recall y el MRR de la evaluacion (el NDCG ya
pondera por la nota, seccion 3.9).

Que mide: ALS, el Two-Tower y el hibrido conmutado (umbral 10), entrenados una
vez con la semilla 42 en el protocolo comun, evaluados en test con negativos
muestreados bajo tres definiciones de relevancia:

  - todas:  toda interaccion de test es relevante (la evaluacion de la tesis);
  - >= 7:   solo los libros puntuados con 7 o mas;
  - >= 8:   solo los puntuados con 8 o mas.

Los candidatos y los negativos son EXACTAMENTE los mismos en las tres (ver
`relevancia_minima` en src/evaluation/evaluator.py): los libros de test con
nota baja siguen en la lista, pero no suman como acierto, o sea que funcionan
como libros que el lector leyo y no le gustaron. Si un modelo solo predijera
"que se lee", ubicaria esos libros tan arriba como los demas y perderia
puntaje al pasar de "todas" a ">= 7".

Control: la fila "todas" debe reproducir la semilla 42 de
resultados/router_pareado_sampleado.csv (mismo orden de entrenamiento: CF y
despues el Two-Tower, ver resultados.md 2026-10-27 sobre el generador de Keras).

Salidas: resultados/sensibilidad_relevancia.csv (metricas por modelo y umbral)
y resultados/sensibilidad_relevancia_pareado.csv (Wilcoxon por lector).

Uso:  python -u experimentos/35_sensibilidad_relevancia.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config_final import cargar_datos, crear_modelo, dir_resultados, crear_hibrido
from src.evaluation.evaluator import evaluate

SEED = 42
K = 10
UMBRALES = [None, 7, 8]
SALIDA = dir_resultados()


class SoloRanking:
    """Delega el ordenamiento en el modelo y saltea la prediccion de
    puntuaciones, que este experimento no usa (evaluate() la calcula siempre
    y en el Two-Tower son ~18 mil llamadas por evaluacion)."""

    def __init__(self, modelo):
        self.modelo = modelo

    def rank_topk(self, *args, **kwargs):
        return self.modelo.rank_topk(*args, **kwargs)

    def predict_rating(self, *args):
        return 0.0


def _p(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a, b):
        return float("nan")
    return float(wilcoxon(a, b).pvalue)


def main():
    t0 = time.time()
    train, test, universo = cargar_datos(split="test", comun=True)
    print("PROTOCOLO COMUN -- train={:,} test={:,} universo={:,}".format(
        len(train), len(test), len(universo)), flush=True)
    for u in UMBRALES[1:]:
        sub = test[test["rating"] >= u]
        print("  nota >= {}: {:.1%} de las interacciones de test, {:,} de {:,} lectores con al menos una".format(
            u, len(sub) / len(test), sub["id_lector"].nunique(), test["id_lector"].nunique()), flush=True)

    cf = crear_modelo("cf_classic", seed=SEED)
    cf.fit(train)
    print("  ALS entrenado ({:.0f}s)".format(time.time() - t0), flush=True)
    tt = crear_modelo("two_tower", seed=SEED)
    tt.fit(train)
    print("  Two-Tower entrenado ({:.0f}s)".format(time.time() - t0), flush=True)
    ro = crear_hibrido(cf, tt, seed=SEED)
    ro.fit(train)
    modelos = [("ALS", cf), ("Two-Tower", tt), ("Hibrido conmutado", ro)]

    filas, pares = [], []
    for umbral in UMBRALES:
        etiqueta = "todas" if umbral is None else ">= {}".format(umbral)
        res = {}
        for nombre, m in modelos:
            r = evaluate(SoloRanking(m), test, universo, train=train, seed=SEED, k=K,
                         relevancia_minima=umbral)
            res[nombre] = r
            filas.append({
                "relevancia": etiqueta, "modelo": nombre,
                "lectores": len(r["_ndcg_por_usuario"]),
                "ndcg@10": r["ndcg@10"], "recall@10": r["recall@10"],
                "hit@10_frio": r.get("hitrate@10_cold", np.nan),
                "hit@10_calido": r.get("hitrate@10_warm", np.nan),
                "mrr": r["mrr"],
            })
        for a, b in [("Two-Tower", "ALS"), ("Hibrido conmutado", "ALS"), ("Hibrido conmutado", "Two-Tower")]:
            na, nb = np.array(res[a]["_ndcg_por_usuario"]), np.array(res[b]["_ndcg_por_usuario"])
            ra, rb = np.array(res[a]["_recall_por_usuario"]), np.array(res[b]["_recall_por_usuario"])
            pares.append({"relevancia": etiqueta, "a": a, "b": b,
                          "ndcg_dif": na.mean() - nb.mean(), "p_ndcg": _p(na, nb),
                          "recall_dif": ra.mean() - rb.mean(), "p_recall": _p(ra, rb)})
        print("\n  relevancia {:6s}".format(etiqueta), flush=True)
        for f in filas[-3:]:
            print("    {:18s} lectores={:4d} ndcg={:.4f} recall={:.4f} hit_frio={:.4f} hit_calido={:.4f}".format(
                f["modelo"], f["lectores"], f["ndcg@10"], f["recall@10"], f["hit@10_frio"], f["hit@10_calido"]), flush=True)
        for p in pares[-3:]:
            print("    {} - {}: ndcg {:+.4f} (p={:.3g}), recall {:+.4f} (p={:.3g})".format(
                p["a"], p["b"], p["ndcg_dif"], p["p_ndcg"], p["recall_dif"], p["p_recall"]), flush=True)

    pd.DataFrame(filas).to_csv(SALIDA / "sensibilidad_relevancia.csv", index=False)
    pd.DataFrame(pares).to_csv(SALIDA / "sensibilidad_relevancia_pareado.csv", index=False)

    ref = pd.read_csv(SALIDA / "router_pareado_sampleado.csv")
    ref = ref[ref["seed"] == SEED].iloc[0]
    todas = {f["modelo"]: f["ndcg@10"] for f in filas if f["relevancia"] == "todas"}
    print("\n  control contra router_pareado_sampleado.csv (semilla {}): ALS {:+.4f}, Two-Tower {:+.4f}, hibrido {:+.4f}".format(
        SEED, todas["ALS"] - ref["ndcg_cf"], todas["Two-Tower"] - ref["ndcg_tt"],
        todas["Hibrido conmutado"] - ref["ndcg_ro"]), flush=True)
    print("\nGuardado en {}/sensibilidad_relevancia*.csv ({:.0f}s)".format(SALIDA, time.time() - t0))


if __name__ == "__main__":
    main()
