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

2026-11-08: el hibrido de la config final promedia, en los libros con mas de
`umbral` interacciones, los percentiles de ALS y del Two-Tower con peso
`peso_cf` para ALS (modo "mixto"; peso 1 = conmutacion pura, el hibrido
anterior). El barrido pasa a ser umbral x peso de ALS, con el Two-Tower de la
config final, y todos los hibridos se evaluan sobre los mismos candidatos
(Multi, del experimento 40). Es la Tabla 3.5 de la tesis.

Todo sobre train_tune_comun -> validation_comun. `test` NO se toca: esto es
seleccion de hiperparametro.

Uso:  python -u experimentos/11_umbral_router.py
Salida: resultados/umbral_router.csv (seed, umbral, peso_als, metricas; las
        filas "CF solo" y "Two-Tower solo" son las referencias)
"""

import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import CONFIG_FINAL, cargar_datos, crear_hibrido, crear_modelo, dir_resultados
from src.evaluation.evaluator import evaluate

_spec = importlib.util.spec_from_file_location("e40", Path(__file__).resolve().parent / "40_mejoras_two_tower.py")
e40 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e40)

SEEDS = [42, 1, 2]
UMBRALES = [0, 5, 10, 20, 30, 50, 100, 300]
PESOS_ALS = [0.3, 0.5, 0.7, 1.0]   # 1.0 = conmutacion pura (solo ALS en los libros con historial)


class Memo:
    """Un ranking por lector y modelo: los 32 hibridos piden los mismos
    rankings de ALS y del Two-Tower (ver experimento 42)."""

    def __init__(self, modelo):
        self.modelo = modelo
        self._clave, self._rk = None, None

    def rank_topk(self, id_lector, candidatos, k):
        clave = (id_lector, id(candidatos), k)
        if clave != self._clave:
            self._clave, self._rk = clave, self.modelo.rank_topk(id_lector, candidatos, k)
        return self._rk

    def predict_rating(self, *args):
        return self.modelo.predict_rating(*args)


def main():
    train, val, universo = cargar_datos(split="validation", comun=True)
    train_libros = set(train["id_libro"])
    final = CONFIG_FINAL["router"]
    print("PROTOCOLO COMUN -- train_tune={:,} validation={:,}".format(len(train), len(val)), flush=True)
    print("config final del hibrido: {} | umbrales {} x pesos de ALS {}".format(final, UMBRALES, PESOS_ALS),
          flush=True)

    filas = []
    for seed in SEEDS:
        t0 = time.time()
        cf = crear_modelo("cf_classic", seed=seed, entrenar_svd=False)
        cf.fit(train)
        tt = crear_modelo("two_tower", seed=seed, criticas_variant="tune")
        tt.fit(train)
        cf, tt = Memo(cf), Memo(tt)
        modelos = {("CF solo", np.nan): cf, ("Two-Tower solo", np.nan): tt}
        for u in UMBRALES:
            for p in PESOS_ALS:
                ro = crear_hibrido(cf, tt, seed=seed, modo="mixto", umbral=u, peso_cf=p)
                ro.fit(train)
                modelos[(u, p)] = ro
        multi = e40.Multi(modelos)
        evaluate(multi, val, universo, train=train, seed=seed)
        for (u, p), rk in multi.rankings.items():
            nd, rc, fr, ca, _ = e40.metricas(rk, val, train_libros)
            filas.append({"seed": seed, "umbral": u, "peso_als": p, "ndcg@10": nd.mean(), "recall@10": rc.mean(),
                          "hit_cold": fr, "hit_warm": ca})
        print("seed {} lista ({:.0f}s)".format(seed, time.time() - t0), flush=True)
        pd.DataFrame(filas).to_csv(dir_resultados() / "umbral_router.csv", index=False)

    d = pd.DataFrame(filas)
    refs = d[d.peso_als.isna()].groupby("umbral", sort=False)["ndcg@10"].mean()
    h = d[d.peso_als.notna()].groupby(["umbral", "peso_als"])["ndcg@10"].mean().unstack()
    print()
    print("PROMEDIO SOBRE {} SEEDS (NDCG@10)".format(len(SEEDS)))
    print(refs.round(4).to_string())
    print()
    print(h.round(4).to_string())
    elegido = h.loc[final.get("umbral", 10), final.get("peso_cf", 1.0) if final.get("modo") == "mixto" else 1.0]
    print()
    print("  config final: ndcg={:.4f} | mejor de la grilla: {:.4f} ({:+.4f})".format(
        elegido, h.max().max(), h.max().max() - elegido))


if __name__ == "__main__":
    main()
