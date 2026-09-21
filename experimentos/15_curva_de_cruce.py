"""Curva de cruce: quien gana en cada temperatura de item (2026-09-17).

Es el resultado que MOTIVA el router -- CF y Two-Tower no son mejor/peor uno que
otro, se reparten el catalogo segun cuanta evidencia colaborativa tiene cada
libro -- y hasta ahora vivia unicamente en el docstring de `router.py`, medido
el 2026-09-09 con el Two-Tower anterior (sin `autor`, sin `editorial`,
epochs=5). No habia csv ni script: era el ultimo numero del capitulo que no se
podia regenerar.

Se mide hit@10 por segmento de popularidad del item en entrenamiento, para CF,
Two-Tower y router. Los aciertos salen de `evaluate()`, que ahora devuelve el
detalle por (lector, item) -- asi la segmentacion usa exactamente la misma
construccion de candidatos que el resto del capitulo, en vez de reimplementarla
(que es de donde salieron los sesgos que costo encontrar).

3 seeds sobre test. No decide nada: es una descripcion del comportamiento de
modelos ya elegidos.

Uso:  python -u experimentos/15_curva_de_cruce.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import cargar_datos, crear_modelo
from src.evaluation.evaluator import evaluate
from src.models.router import RouterRecommender

SEEDS = [42, 1, 2]
SEGMENTOS = [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 5, "3-5"),
             (6, 20, "6-20"), (21, 100, "21-100"), (101, 10**9, "101+")]
SALIDA = Path(__file__).resolve().parents[1] / "resultados"


def main():
    train, test, universo = cargar_datos(split="test", comun=True)
    pop = train.groupby("id_libro").size().to_dict()
    print("PROTOCOLO COMUN -- train={:,} test={:,}\n".format(len(train), len(test)), flush=True)

    filas = []
    for seed in SEEDS:
        t0 = time.time()
        cf = crear_modelo("cf_classic", seed=seed)
        cf.fit(train)
        tt = crear_modelo("two_tower", seed=seed)
        tt.fit(train)
        ro = RouterRecommender(umbral=10, seed=seed, cf=cf, tt=tt)
        ro.fit(train)
        print("seed {} -- modelos entrenados ({:.0f}s)".format(seed, time.time() - t0), flush=True)

        for nombre, modelo in [("CF", cf), ("Two-Tower", tt), ("ROUTER", ro)]:
            r = evaluate(modelo, test, universo, train=train, seed=seed)
            d = pd.DataFrame(r["_aciertos_por_item"], columns=["lector", "libro", "acierto"])
            d["pop"] = d["libro"].map(pop).fillna(0).astype(int)
            for lo, hi, etq in SEGMENTOS:
                m = (d["pop"] >= lo) & (d["pop"] <= hi)
                if not m.any():
                    continue
                filas.append({"seed": seed, "modelo": nombre, "segmento": etq,
                              "n": int(m.sum()), "hit@10": float(d.loc[m, "acierto"].mean())})
        pd.DataFrame(filas).to_csv(SALIDA / "curva_de_cruce.csv", index=False)

    d = pd.DataFrame(filas)
    tabla = d.groupby(["modelo", "segmento"], sort=False)["hit@10"].mean().unstack()
    tabla = tabla[[e for _, _, e in SEGMENTOS if e in tabla.columns]]
    n_por_seg = d[d.modelo == "CF"].groupby("segmento", sort=False)["n"].mean()

    print("\n" + "=" * 78)
    print("HIT@10 POR TEMPERATURA DEL ITEM ({} seeds)\n".format(len(SEEDS)))
    print("  {:12s}".format("filas de test") +
          "".join("{:>9.0f}".format(n_por_seg[c]) for c in tabla.columns))
    print("  {:12s}".format("") + "".join("{:>9s}".format(c) for c in tabla.columns))
    for m in ["CF", "Two-Tower", "ROUTER"]:
        print("  {:12s}".format(m) + "".join("{:>9.4f}".format(tabla.loc[m, c]) for c in tabla.columns))
    print("  {:12s}".format("gana") + "".join(
        "{:>9s}".format("TT" if tabla.loc["Two-Tower", c] > tabla.loc["CF", c] else "CF")
        for c in tabla.columns))

    cruce = [c for c in tabla.columns if tabla.loc["CF", c] > tabla.loc["Two-Tower", c]]
    print("\n  El Two-Tower domina hasta el segmento anterior a '{}'.".format(cruce[0] if cruce else "—"))
    frio = d[(d.segmento == "0") & (d.modelo.isin(["CF", "Two-Tower"]))]
    print("  Cobertura del segmento mas frio: {:.0f} filas de test ({:.1f}% del total)".format(
        n_por_seg["0"], 100 * n_por_seg["0"] / n_por_seg.sum()))
    print("\nGuardado en {}/curva_de_cruce.csv".format(SALIDA))


if __name__ == "__main__":
    main()
