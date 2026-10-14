"""CF clasico (plan, seccion 6.1 y 7): dos librerias, cada una resuelve la
variante para la que esta pensada.

- `surprise` (SVD): variante regresion -- predict_rating(), RMSE/MAE nativo.
- `implicit` (ALS): variante ranking -- rank_topk(), pensado para top-N sobre
  matrices sparse. Se usa el rating explicito directo como "confidence" (una
  simplificacion habitual para adaptar datos explicitos a ALS implicito).

Cold-start: ninguna de las dos librerias tiene forma de generalizar a un
lector/libro nunca visto en train -- es exactamente la limitacion que motiva
H2 (el CF puro colapsa en cold-start). Ver docstrings de predict_rating/
rank_topk para el fallback de cada caso.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares
from surprise import SVD, Dataset, Reader

from src.models.base import BaseRecommender


class CFClassicRecommender(BaseRecommender):
    def __init__(
        self,
        svd_factors: int = 20,
        svd_reg_all: float = 0.1,
        svd_epochs: int = 20,
        svd_lr: float = 0.005,
        als_factors: int = 10,
        als_iterations: int = 15,
        als_regularization: float = 0.05,
        als_alpha: float = 1.0,
        entrenar_svd: bool = True,
        seed: int = 42,
    ):
        """Defaults tuneados con `train_tune`/`validation` (2026-09-07, ver
        resultados.md) -- NUNCA con `test`, eso es leakage. svd_reg_all=0.1
        (vs 0.02 default) baja RMSE. als_factors=10 (vs 50 default) sube
        NDCG@10 -- mas factores sobreajusta con este volumen de interacciones
        por lector/libro. (Primer intento, con test en vez de validacion,
        habia dado reg_all=0.15/factors=20 -- valores parecidos, no identicos,
        justo la razon por la que separar validacion importa.)"""
        self.svd_factors = svd_factors
        self.svd_reg_all = svd_reg_all
        # svd_epochs / svd_lr (2026-09-21): nunca se tunearon (quedaron en los
        # defaults de surprise, 20 y 0,005). Aparecio al sumar BaselineOnly, que
        # solo con sesgos predice la nota mejor que este SVD. Los defaults
        # conservan el comportamiento de las tablas publicadas.
        self.svd_epochs = svd_epochs
        self.svd_lr = svd_lr
        self.als_factors = als_factors
        self.als_iterations = als_iterations
        self.als_regularization = als_regularization
        # als_alpha (2026-09-21): escala la confianza de ALS (implicit hace
        # Cui = alpha * rating). Nunca estuvo en la grilla: con 1.0 un rating 1
        # pesa lo mismo que un par no observado. El default conserva el
        # comportamiento con el que se corrieron todas las tablas.
        self.als_alpha = als_alpha
        # entrenar_svd (2026-09-24): la tesis presenta este modelo como DOS, SVD
        # (nota, fila `svd` aparte) y ALS (ranking). Con False se entrena solo
        # ALS, para medir su costo sin el del SVD (experimento 14). El ranking
        # no cambia; predict_rating queda sin SVD y devuelve la media global.
        self.entrenar_svd = entrenar_svd
        self.seed = seed
        self.media_global = 0.0

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        self.media_global = float(train["rating"].mean())

        # -- surprise: SVD para prediccion de rating --
        self.svd = None
        if self.entrenar_svd:
            reader = Reader(rating_scale=(1, 10))
            data = Dataset.load_from_df(train[["id_lector", "id_libro", "rating"]], reader)
            trainset = data.build_full_trainset()
            self.svd = SVD(n_factors=self.svd_factors, reg_all=self.svd_reg_all, n_epochs=self.svd_epochs,
                           lr_all=self.svd_lr, random_state=self.seed)
            self.svd.fit(trainset)

        # -- implicit: ALS para ranking --
        lectores = train["id_lector"].unique()
        libros = train["id_libro"].unique()
        self.lector_idx = {u: i for i, u in enumerate(lectores)}
        self.libro_idx = {b: i for i, b in enumerate(libros)}

        filas = train["id_lector"].map(self.lector_idx).to_numpy()
        cols = train["id_libro"].map(self.libro_idx).to_numpy()
        matriz = sp.csr_matrix(
            (train["rating"].to_numpy(dtype=np.float32), (filas, cols)),
            shape=(len(lectores), len(libros)),
        )
        self.als = AlternatingLeastSquares(
            factors=self.als_factors,
            iterations=self.als_iterations,
            regularization=self.als_regularization,
            alpha=self.als_alpha,
            random_state=self.seed,
        )
        self.als.fit(matriz)

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        """`surprise` ya maneja lector/libro no vistos internamente, sin
        fallback manual: el SVD sesgado predice media global + sesgo del lector
        (si es conocido) + sesgo del libro (si es conocido), y el producto de
        factores solo cuando conoce a los dos. Ambos desconocidos -> la media
        global. Sin SVD entrenado (entrenar_svd=False) -> la media global."""
        if self.svd is None:
            return self.media_global
        return self.svd.predict(id_lector, id_libro).est

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        """Libro nunca visto en train -> sin vector en `item_factors`, queda
        al fondo del ranking (CF no tiene ninguna señal sobre el, ver H2).
        Lector nunca visto -> no hay vector de usuario, se devuelve el orden
        de entrada tal cual (ninguna preferencia posible)."""
        if id_lector not in self.lector_idx:
            return candidatos[:k]

        user_vec = self.als.user_factors[self.lector_idx[id_lector]]
        scores = [
            user_vec @ self.als.item_factors[self.libro_idx[c]]
            if c in self.libro_idx
            else -np.inf
            for c in candidatos
        ]
        orden = np.argsort(scores)[::-1][:k]
        return [candidatos[i] for i in orden]
