"""Segunda ronda de mejoras del Two-Tower y del hibrido (2026-11-08).

Los experimentos 40 y 41 dejaron dos selecciones en el borde de lo explorado:

  - Two-Tower: ponderar cada ejemplo por la nota mejora, y la ponderacion
    cuadratica (+0.0046, 3/3) le gana a la lineal (+0.0032). No se probo nada
    mas fuerte. Aca: exponentes 2, 3 y 4 sobre la nota (normalizados a media 1).
  - Hibrido mixto (Two-Tower solo en los libros con hasta `umbral`
    interacciones, promedio de percentiles en el resto): los mejores valores
    fueron umbral 0 (el menor probado) y peso de ALS 0,7 (el mayor). Aca: la
    grilla umbral {0, 5, 10, 20} x peso de ALS {0,5, 0,6, 0,7, 0,8}, con cada
    Two-Tower.

Referencias en la misma corrida: el Two-Tower vigente y el hibrido conmutado
vigente (switch, umbral 10). Validacion, tres semillas, mismos candidatos para
todos; el generador de Keras se reinicia antes de cada Two-Tower.

Uso:  python -u experimentos/42_ajuste_peso_nota_y_mixto.py
Salida: resultados/ajuste_peso_nota_y_mixto.csv
        resultados/ajuste_peso_nota_y_mixto_por_lector.parquet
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

_spec = importlib.util.spec_from_file_location("e40", Path(__file__).resolve().parent / "40_mejoras_two_tower.py")
e40 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e40)

SEEDS = [42, 1, 2]
TWO_TOWERS = {"TT vigente": {}, "TT nota^2": {"peso_nota": 2.0}, "TT nota^3": {"peso_nota": 3.0},
              "TT nota^4": {"peso_nota": 4.0}}
UMBRALES = [0, 5, 10, 20]
PESOS_ALS = [0.5, 0.6, 0.7, 0.8]
REF_TT, REF_HIB = "TT vigente", "Híbrido conmutado u10 + TT vigente"


class Memo:
    """Recuerda el ultimo ranking pedido (mismo lector y misma lista de
    candidatos): los 65 hibridos de cada lector piden los mismos rankings de
    ALS y de cada Two-Tower, que asi se calculan una sola vez."""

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
    t0 = time.time()
    train, val, universo = cargar_datos(split="validation", comun=True)
    train_libros = set(train["id_libro"])
    filas, por_lector = [], []
    for seed in SEEDS:
        cf = crear_modelo("cf_classic", seed=seed, entrenar_svd=False)
        cf.fit(train)
        cf = Memo(cf)
        modelos = {"ALS": cf}
        for nombre_tt, extra in TWO_TOWERS.items():
            e40.reiniciar_generador_keras()
            tt = crear_modelo("two_tower", seed=seed, criticas_variant="tune", **extra)
            tt.fit(train)
            tt = Memo(tt)
            modelos[nombre_tt] = tt
            if nombre_tt == "TT vigente":
                modelos[REF_HIB] = RouterRecommender(umbral=10, seed=seed, cf=cf, tt=tt)
            for u in UMBRALES:
                for p in PESOS_ALS:
                    modelos[f"Híbrido mixto u{u} pALS {p:g} + {nombre_tt}"] = RouterRecommender(
                        umbral=u, modo="mixto", peso_cf=p, seed=seed, cf=cf, tt=tt)
            print(f"  seed {seed} {nombre_tt} entrenado ({time.time() - t0:.0f}s)", flush=True)
        for m in modelos.values():
            if isinstance(m, RouterRecommender):
                m.fit(train)
        multi = e40.Multi(modelos)
        evaluate(multi, val, universo, train=train, seed=seed)
        nds = {}
        for nombre, rk in multi.rankings.items():
            nd, rc, fr, ca, lectores = e40.metricas(rk, val, train_libros)
            nds[nombre] = nd
            filas.append({"seed": seed, "modelo": nombre, "ndcg@10": nd.mean(), "recall@10": rc.mean(),
                          "hit@10_frio": fr, "hit@10_calido": ca})
            por_lector.append(pd.DataFrame({"seed": seed, "modelo": nombre, "id_lector": lectores, "ndcg@10": nd}))
        for f in filas:
            if f["seed"] != seed:
                continue
            ref = nds[REF_TT] if f["modelo"].startswith("TT") else nds[REF_HIB]
            nd = nds[f["modelo"]]
            f["dif_vs_referencia"] = nd.mean() - ref.mean()
            f["p_vs_referencia"] = float(wilcoxon(nd, ref).pvalue) if not np.allclose(nd, ref) else np.nan
        print(f"  seed {seed} evaluada ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(filas).to_csv(dir_resultados() / "ajuste_peso_nota_y_mixto.csv", index=False)
        pd.concat(por_lector, ignore_index=True).to_parquet(
            dir_resultados() / "ajuste_peso_nota_y_mixto_por_lector.parquet", index=False)

    d = pd.DataFrame(filas)
    res = d.groupby("modelo", sort=False).agg(ndcg=("ndcg@10", "mean"), dif=("dif_vs_referencia", "mean"),
                                             minimo=("dif_vs_referencia", "min"),
                                             sig=("p_vs_referencia", lambda s: int((s < 0.05).sum())),
                                             frio=("hit@10_frio", "mean"), calido=("hit@10_calido", "mean"))
    print("\nTwo-Tower (dif contra el vigente; minimo por semilla; semillas con p<0,05):")
    print(res[res.index.str.startswith("TT")].round(4).to_string())
    print("\nHibridos (dif contra el conmutado vigente), los 15 mejores:")
    print(res[res.index.str.startswith("Híbrido")].sort_values("ndcg", ascending=False).head(15).round(4).to_string())
    print(f"\n({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
