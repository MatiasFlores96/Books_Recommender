"""Re-barrido del umbral del router con el Two-Tower actual (2026-09-16).

Por que: `umbral=10` se eligio en validacion el 2026-09-09, cuando el Two-Tower
era mas debil (sin `autor`, sin `editorial`, epochs=5). Desde entonces el
Two-Tower mejoro bastante, y eso deberia correr el punto optimo de corte HACIA
ARRIBA -- si el componente frio es mejor, conviene cederle mas rango del
catalogo antes de pasarle la mano a CF.

La evidencia de que el punto se movio ya esta medida: la ventaja del router
sobre el Two-Tower se achico de +0.0166 a +0.0073 (y en Recall a +0.0001) entre
aquella corrida y hoy. Eso es exactamente lo que se espera si el umbral quedo
demasiado bajo: el router le esta dando a CF items que hoy el Two-Tower ordena
mejor.

Interpretacion de los extremos, para leer la curva:
  - umbral=0     -> solo los items SIN interacciones van al Two-Tower; el resto
                    lo atiende CF. Es "CF con un parche de cold-start".
  - umbral alto  -> todo va al Two-Tower; el router CONVERGE al Two-Tower puro.
Asi que la curva tiene que empezar cerca de CF, subir, y volver a bajar hacia
el valor del Two-Tower solo. Donde este el maximo es el umbral correcto.

Eficiencia: CF y el Two-Tower se entrenan UNA vez por seed y se reusan para
todos los umbrales (para eso existen los parametros `cf`/`tt` del router); lo
unico que cambia entre umbrales es la regla de conmutacion.

Todo sobre train_tune_comun -> validation_comun. `test` NO se toca: esto es
seleccion de hiperparametro.

Uso:  python -u experimentos/11_umbral_router.py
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
UMBRALES = [0, 5, 10, 20, 30, 50, 100, 300]
SALIDA = Path(__file__).resolve().parents[1] / "resultados"


def main():
    train, val, universo = cargar_datos(split="validation", comun=True)
    print("PROTOCOLO COMUN -- train_tune={:,} validation={:,}".format(len(train), len(val)),
          flush=True)
    print("umbral actual: 10 | barrido: {}\n".format(UMBRALES), flush=True)

    filas = []
    for seed in SEEDS:
        print("=" * 70)
        t0 = time.time()
        cf = crear_modelo("cf_classic", seed=seed)
        cf.fit(train)
        tt = crear_modelo("two_tower", seed=seed, criticas_variant="tune")
        tt.fit(train)
        print("seed {} -- componentes entrenados ({:.0f}s)".format(seed, time.time() - t0),
              flush=True)

        # referencias: los dos componentes solos, con el MISMO evaluador
        for nombre, modelo in [("CF solo", cf), ("Two-Tower solo", tt)]:
            r = evaluate(modelo, val, universo, train=train, seed=seed)
            print("  {:16s} ndcg={:.4f} recall={:.4f} cold={:.4f} warm={:.4f}".format(
                nombre, r["ndcg@10"], r["recall@10"],
                r.get("hitrate@10_cold", np.nan), r.get("hitrate@10_warm", np.nan)), flush=True)
            filas.append({"seed": seed, "umbral": nombre, "ndcg@10": r["ndcg@10"],
                          "recall@10": r["recall@10"],
                          "hit_cold": r.get("hitrate@10_cold", np.nan),
                          "hit_warm": r.get("hitrate@10_warm", np.nan)})

        for u in UMBRALES:
            t1 = time.time()
            ro = RouterRecommender(umbral=u, seed=seed, cf=cf, tt=tt)
            ro.fit(train)
            r = evaluate(ro, val, universo, train=train, seed=seed)
            marca = "  <-- actual" if u == 10 else ""
            print("  umbral={:<5d}      ndcg={:.4f} recall={:.4f} cold={:.4f} warm={:.4f}"
                  "  ({:.0f}s){}".format(
                      u, r["ndcg@10"], r["recall@10"],
                      r.get("hitrate@10_cold", np.nan), r.get("hitrate@10_warm", np.nan),
                      time.time() - t1, marca), flush=True)
            filas.append({"seed": seed, "umbral": u, "ndcg@10": r["ndcg@10"],
                          "recall@10": r["recall@10"],
                          "hit_cold": r.get("hitrate@10_cold", np.nan),
                          "hit_warm": r.get("hitrate@10_warm", np.nan)})
        pd.DataFrame(filas).to_csv(SALIDA / "umbral_router.csv", index=False)

    d = pd.DataFrame(filas)
    m = d.groupby("umbral", sort=False)[["ndcg@10", "recall@10", "hit_cold", "hit_warm"]].mean()
    print("\n" + "=" * 70)
    print("PROMEDIO SOBRE {} SEEDS\n".format(len(SEEDS)))
    print(m.round(4).to_string())

    solo_num = d[d.umbral.apply(lambda x: not isinstance(x, str))]
    mm = solo_num.groupby("umbral")["ndcg@10"].mean()
    mejor = mm.idxmax()
    actual = mm.get(10, float("nan"))
    print("\n  umbral actual (10): ndcg={:.4f}".format(actual))
    print("  mejor del barrido ({}): ndcg={:.4f}  ({:+.4f})".format(mejor, mm.max(), mm.max() - actual))
    if mejor == 10:
        print("  => el umbral 10 SE SOSTIENE con el Two-Tower actual")
    elif mm.max() - actual < 0.003:
        print("  => el mejor esta por encima de 10 pero DENTRO DEL RUIDO (~0.003): no se adopta")
    else:
        print("  => OJO: conviene mover el umbral a {}".format(mejor))
    print("\nGuardado en {}/umbral_router.csv".format(SALIDA))


if __name__ == "__main__":
    main()
