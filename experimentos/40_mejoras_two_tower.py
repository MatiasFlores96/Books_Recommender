"""Pruebas para mejorar el Two-Tower y el hibrido conmutado (2026-11-08,
pedido de Matt: "probaria cosas para mejorar al Two-Tower; a los otros ya los
dejaria asi").

Dos ideas que salen de los resultados de la tesis:

  1. Fidelidad al autor (experimento 36): el content-based con atributos le
     gana al Two-Tower en los libros de autores que el lector ya leyo, porque
     su perfil suma las notas del lector por autor. La torre del lector del
     Two-Tower es solo un identificador. `perfil_lector` le suma un perfil de
     los autores (y editoriales) que leyo, ponderado por sus notas (ver
     PerfilUserTower en src/models/two_tower.py). El perfil de contenido de la
     Tabla B.1 era de resumenes, no de autores.
  2. La nota en el entrenamiento (seccion 5.5, experimento 35): el Two-Tower
     trata un 1 como un 10. `peso_nota` pondera cada ejemplo por su nota
     ("lineal": nota / nota media; "umbral": 1 si es 7 o mas, 0,5 si no).

Procedimiento de la seccion 3.8: validacion (train_tune -> validation), tres
semillas, cada variante contra la configuracion vigente. Se adopta si mejora el
NDCG@10 en mas de 0.003 y en las tres semillas. Ademas del Two-Tower se mide el
hibrido conmutado que lo usa (ALS + esa variante, umbral 10), sobre exactamente
los mismos candidatos.

El generador global de Keras (el que usa el dropout de cold-start) se reinicia
antes de cada entrenamiento: asi cada Two-Tower es "el primero del proceso" y
las variantes no se contaminan entre si por el orden (resultados.md,
2026-10-27).

Uso:  python -u experimentos/40_mejoras_two_tower.py [variante ...]
Salida: resultados/mejoras_two_tower.csv (una fila por variante, semilla y modelo)
        resultados/mejoras_two_tower_por_lector.parquet (NDCG@10 por lector)
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config_final import cargar_datos, crear_modelo, dir_resultados
from src.evaluation.evaluator import evaluate
from src.evaluation.metrics import ndcg_at_k, recall_at_k
from src.models.router import RouterRecommender

SEEDS = [42, 1, 2]
K = 10
VARIANTES = {
    "vigente": {},
    "perfil autor": {"perfil_lector": ("autor",)},
    "perfil autor y editorial": {"perfil_lector": ("autor", "editorial")},
    "peso por nota (lineal)": {"peso_nota": "lineal"},
    "peso por nota (umbral 7)": {"peso_nota": "umbral"},
}
SALIDA = dir_resultados()


def reiniciar_generador_keras():
    from keras.src.backend.common import global_state
    global_state.set_global_attribute("global_seed_generator", None)


class Multi:
    """Varios modelos sobre los mismos candidatos (ver experimento 36)."""

    def __init__(self, modelos):
        self.modelos = modelos
        self.rankings = {n: {} for n in modelos}

    def predict_rating(self, *args):
        return 0.0

    def rank_topk(self, id_lector, candidatos, k):
        for n, m in self.modelos.items():
            self.rankings[n][id_lector] = m.rank_topk(id_lector, candidatos, k)
        return self.rankings[next(iter(self.modelos))][id_lector]


def metricas(rankings, ev, train_libros):
    nd, rc, frio, calido, lectores = [], [], [], [], []
    for lector, g in ev.groupby("id_lector"):
        pos = dict(zip(g["id_libro"], g["rating"]))
        rk = rankings[lector]
        nd.append(ndcg_at_k(pos, rk, K))
        rc.append(recall_at_k(set(pos), rk, K))
        top = set(rk[:K])
        for b in pos:
            (frio if b not in train_libros else calido).append(b in top)
        lectores.append(lector)
    return np.array(nd), np.array(rc), np.mean(frio), np.mean(calido), lectores


def main(nombres):
    t0 = time.time()
    train, val, universo = cargar_datos(split="validation", comun=True)
    train_libros = set(train["id_libro"])
    filas, por_lector = [], []
    ruta = SALIDA / "mejoras_two_tower.csv"
    for seed in SEEDS:
        cf = crear_modelo("cf_classic", seed=seed, entrenar_svd=False)
        cf.fit(train)
        base_nd = {}
        for nombre in nombres:
            t1 = time.time()
            reiniciar_generador_keras()
            tt = crear_modelo("two_tower", seed=seed, criticas_variant="tune", **VARIANTES[nombre])
            tt.fit(train)
            ro = RouterRecommender(umbral=10, seed=seed, cf=cf, tt=tt)
            ro.fit(train)
            multi = Multi({"Two-Tower": tt, "Híbrido conmutado": ro})
            evaluate(multi, val, universo, train=train, seed=seed)
            for modelo in multi.modelos:
                nd, rc, fr, ca, lectores = metricas(multi.rankings[modelo], val, train_libros)
                if nombre == "vigente":
                    base_nd[modelo] = nd
                ref = base_nd.get(modelo)
                p = float(wilcoxon(nd, ref).pvalue) if ref is not None and not np.allclose(nd, ref) else np.nan
                filas.append({"variante": nombre, "seed": seed, "modelo": modelo, "ndcg@10": nd.mean(),
                              "recall@10": rc.mean(), "hit@10_frio": fr, "hit@10_calido": ca,
                              "dif_ndcg_vs_vigente": nd.mean() - ref.mean() if ref is not None else np.nan,
                              "p_vs_vigente": p})
                por_lector.append(pd.DataFrame({"variante": nombre, "seed": seed, "modelo": modelo,
                                                "id_lector": lectores, "ndcg@10": nd}))
            f_tt, f_ro = filas[-2], filas[-1]
            print(f"  seed {seed:2d} {nombre:26s} TT {f_tt['ndcg@10']:.4f} ({f_tt['dif_ndcg_vs_vigente']:+.4f}) "
                  f"frio {f_tt['hit@10_frio']:.4f} | hibrido {f_ro['ndcg@10']:.4f} "
                  f"({f_ro['dif_ndcg_vs_vigente']:+.4f})  [{time.time() - t1:.0f}s]", flush=True)
            pd.DataFrame(filas).to_csv(ruta, index=False)
            pd.concat(por_lector, ignore_index=True).to_parquet(SALIDA / "mejoras_two_tower_por_lector.parquet",
                                                               index=False)

    d = pd.DataFrame(filas)
    print("\n" + "=" * 78 + "\nResumen (media de 3 semillas; dif contra la vigente; semillas con mejora y con p<0,05)")
    for modelo, dm in d.groupby("modelo", sort=False):
        print(f"\n{modelo}:")
        for nombre, g in dm.groupby("variante", sort=False):
            mejora = int((g["dif_ndcg_vs_vigente"] > 0).sum())
            sig = int((g["p_vs_vigente"] < 0.05).sum())
            adopta = (g["dif_ndcg_vs_vigente"].mean() > 0.003) and mejora == len(g)
            print(f"  {nombre:26s} NDCG {g['ndcg@10'].mean():.4f}  dif {g['dif_ndcg_vs_vigente'].mean():+.4f}  "
                  f"mejora {mejora}/{len(g)}  p<0,05 {sig}/{len(g)}  frio {g['hit@10_frio'].mean():.4f}  "
                  f"calido {g['hit@10_calido'].mean():.4f}" + ("   <- supera el criterio de la 3.8" if adopta and nombre != "vigente" else ""))
    print(f"\n({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    pedidas = sys.argv[1:] or list(VARIANTES)
    assert pedidas[0] == "vigente", "la primera variante tiene que ser la vigente (es la referencia)"
    main(pedidas)
