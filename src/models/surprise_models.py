"""Modelos de prediccion de nota de `surprise`, bajo la interfaz comun.

- "pmf":      Probabilistic Matrix Factorization (Salakhutdinov & Mnih, 2008).
              En surprise es SVD sin sesgos: est = q_i . p_u
- "nmf":      factorizacion con factores NO NEGATIVOS (Luo et al., 2014, la
              version para notas): est = q_i . p_u, con p_u, q_i >= 0
- "baseline": solo sesgos, sin personalizar la interaccion:
              est = mu + b_u + b_i. Mide cuanto del RMSE se explica sin
              factores latentes.
- "svdpp":    SVD++ (Koren, 2008): SVD sesgado + el conjunto de libros que el
              lector puntuo como senal implicita. Lento en surprise.
- "svd":      SVD con sesgos (Koren, Bell & Volinsky, 2009): est = mu + b_u +
              b_i + q_i . p_u. Es el MISMO SVD que CF clasico usa para predecir
              la nota (2026-09-24: la tesis separa CF en sus dos partes, SVD
              para la nota y ALS para el ranking); con los mismos parametros y
              semilla da predicciones identicas. Lo nuevo es su ranking por
              nota predicha, como PMF y NMF.

Todos estan pensados para predecir la nota. Para rankear se ordena por la
nota predicha (misma logica que las variantes de regresion de Neural CF y del
Two-Tower): se calcula vectorizado con los parametros aprendidos, sin llamar a
predict() libro por libro (inviable en el catalogo completo).

Libro nunca visto en train -> sin factores -> al final del ranking, en el orden
de entrada (como Neural CF). Lector nunca visto -> orden de entrada, como el
resto de los personalizados. predict_rating usa predict() de surprise, que ya
maneja los ids desconocidos (media global + los sesgos que conozca).
"""

import numpy as np
import pandas as pd
from surprise import NMF, SVD, BaselineOnly, Dataset, Reader, SVDpp

from src.models.base import BaseRecommender


class SurpriseRecommender(BaseRecommender):
    def __init__(self, algoritmo: str, seed: int = 42, **params):
        assert algoritmo in ("pmf", "nmf", "baseline", "svdpp", "svd"), algoritmo
        self.algoritmo = algoritmo
        self.seed = seed
        self.params = params
        self.media_global = 0.0

    def _construir(self):
        p = dict(self.params)
        if self.algoritmo == "pmf":
            return SVD(biased=False, random_state=self.seed, **p)
        if self.algoritmo == "svd":
            return SVD(random_state=self.seed, **p)
        if self.algoritmo == "nmf":
            return NMF(random_state=self.seed, **p)
        if self.algoritmo == "svdpp":
            return SVDpp(random_state=self.seed, **p)
        return BaselineOnly(verbose=False, **p)   # ALS de sesgos: deterministico

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        self.media_global = float(train["rating"].mean())
        data = Dataset.load_from_df(train[["id_lector", "id_libro", "rating"]],
                                    Reader(rating_scale=(1, 10)))
        self.trainset = data.build_full_trainset()
        self.algo = self._construir()
        self.algo.fit(self.trainset)
        ts = self.trainset
        self.lector_idx = {ts.to_raw_uid(u): u for u in ts.all_users()}
        self.libro_idx = {ts.to_raw_iid(i): i for i in ts.all_items()}

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        return float(self.algo.predict(id_lector, id_libro).est)

    def _estimar(self, u: int, items: np.ndarray) -> np.ndarray:
        a, mu = self.algo, self.trainset.global_mean
        if self.algoritmo == "baseline":
            return mu + a.bu[u] + a.bi[items]
        if self.algoritmo == "pmf":
            return a.qi[items] @ a.pu[u]
        if self.algoritmo == "svd":
            return mu + a.bu[u] + a.bi[items] + a.qi[items] @ a.pu[u]
        if self.algoritmo == "nmf":
            est = a.qi[items] @ a.pu[u]
            return est + mu + a.bu[u] + a.bi[items] if a.biased else est
        # svdpp: el vector del lector incorpora los libros que puntuo
        vistos = [j for j, _ in self.trainset.ur[u]]
        implicito = a.yj[vistos].sum(axis=0) / np.sqrt(len(vistos)) if vistos else 0.0
        return mu + a.bu[u] + a.bi[items] + a.qi[items] @ (a.pu[u] + implicito)

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        if id_lector not in self.lector_idx:
            return candidatos[:k]
        validos = [c for c in candidatos if c in self.libro_idx]
        if not validos:
            return candidatos[:k]
        items = np.array([self.libro_idx[c] for c in validos])
        scores = self._estimar(self.lector_idx[id_lector], items)
        orden = np.argsort(scores)[::-1]
        ranking = [validos[j] for j in orden]
        faltantes = [c for c in candidatos if c not in self.libro_idx]
        return (ranking + faltantes)[:k]
