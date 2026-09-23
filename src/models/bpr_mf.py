"""BPR-MF: factorizacion de matrices entrenada con Bayesian Personalized Ranking
(Rendle et al., UAI 2009), via `implicit`.

Por que esta baseline: es el control mas limpio del Two-Tower. Usa la MISMA
perdida por pares (BPR) pero solo con IDs, sin contenido ni atributos, y un
producto punto fijo. La diferencia entre los dos mide cuanto aporta el
contenido con el objetivo de entrenamiento constante.

Datos implicitos: cada libro puntuado es un positivo (leyo / no leyo); la nota
no se usa. `implicit` agrega un sesgo por libro como un factor extra, que queda
incluido en el producto punto. `verify_negative_samples` evita que un libro que
el lector si leyo se samplee como negativo.

Libro nunca visto en train -> sin factores -> -inf. Lector nunca visto -> orden
de entrada. No predice notas: predict_rating devuelve la media global.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.bpr import BayesianPersonalizedRanking

from src.models.base import BaseRecommender


class BPRMFRecommender(BaseRecommender):
    def __init__(self, factors: int = 64, learning_rate: float = 0.01,
                 regularization: float = 0.01, iterations: int = 100, seed: int = 42):
        self.factors = factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.iterations = iterations
        self.seed = seed
        self.media_global = 0.0

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        self.media_global = float(train["rating"].mean())
        lectores = train["id_lector"].unique()
        libros = train["id_libro"].unique()
        self.lector_idx = {u: i for i, u in enumerate(lectores)}
        self.libro_idx = {b: i for i, b in enumerate(libros)}
        filas = train["id_lector"].map(self.lector_idx).to_numpy()
        cols = train["id_libro"].map(self.libro_idx).to_numpy()
        matriz = sp.csr_matrix((np.ones(len(train), dtype=np.float32), (filas, cols)),
                               shape=(len(lectores), len(libros)))
        self.modelo = BayesianPersonalizedRanking(
            factors=self.factors, learning_rate=self.learning_rate,
            regularization=self.regularization, iterations=self.iterations,
            verify_negative_samples=True, random_state=self.seed,
        )
        self.modelo.fit(matriz, show_progress=False)

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        """BPR ordena, no predice notas: media global."""
        return self.media_global

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        if id_lector not in self.lector_idx:
            return candidatos[:k]
        u = self.modelo.user_factors[self.lector_idx[id_lector]]
        idxs = np.array([self.libro_idx.get(c, -1) for c in candidatos])
        scores = np.full(len(candidatos), -np.inf, dtype=np.float32)
        ok = idxs >= 0
        if ok.any():
            scores[ok] = self.modelo.item_factors[idxs[ok]] @ u
        orden = np.argsort(scores)[::-1][:k]
        return [candidatos[i] for i in orden]
