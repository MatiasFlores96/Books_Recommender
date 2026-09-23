"""User-kNN colaborativo (vecinos mas cercanos lector-lector).

El espejo de item_knn.py: en vez de "este libro se parece a los que leiste",
"lectores parecidos a vos leyeron este libro". Misma formulacion (la de
Dacrema, Cremonesi & Jannach, RecSys 2019, para UserKNNCF):

    sim(u,v) = <x_u, x_v> / (||x_u|| * ||x_v|| + shrink)

donde x_u es la fila del lector u en la matriz lector-libro (con las notas).
Cada lector conserva sus `k` vecinos mas parecidos (sin si mismo).

Score de ranking: score(u,i) = suma sobre los vecinos v de sim(u,v) * r_vi.
predict_rating: la misma suma normalizada por la suma de similitudes de los
vecinos que puntuaron i (escala 1-10), igual criterio que item-kNN.

Libro nunca visto en train -> nadie lo puntuo -> -inf (fondo del ranking).
Lector nunca visto -> sin vecinos -> orden de entrada, como el resto.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.models.base import BaseRecommender

BLOQUE = 512  # lectores por bloque al calcular la similitud


class UserKNNRecommender(BaseRecommender):
    def __init__(self, k: int = 300, shrink: float = 100.0, seed: int = 42):
        self.k = k
        self.shrink = shrink
        self.seed = seed   # deterministico; se acepta por la firma comun
        self.media_global = 0.0
        self.lector_idx: dict[str, int] = {}
        self.libro_idx: dict[str, int] = {}

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        self.media_global = float(train["rating"].mean())
        lectores = train["id_lector"].unique()
        libros = train["id_libro"].unique()
        self.lector_idx = {u: i for i, u in enumerate(lectores)}
        self.libro_idx = {b: i for i, b in enumerate(libros)}
        n_u, n_i = len(lectores), len(libros)

        filas = train["id_lector"].map(self.lector_idx).to_numpy()
        cols = train["id_libro"].map(self.libro_idx).to_numpy()
        datos = train["rating"].to_numpy(dtype=np.float32)
        self.X = sp.csr_matrix((datos, (filas, cols)), shape=(n_u, n_i))
        normas = np.sqrt(np.asarray(self.X.multiply(self.X).sum(axis=1)).ravel()) + 1e-8
        XT = self.X.T.tocsr()

        indptr, indices, valores = [0], [], []
        for ini in range(0, n_u, BLOQUE):
            fin = min(ini + BLOQUE, n_u)
            D = np.asarray((self.X[ini:fin] @ XT).todense(), dtype=np.float32)
            D /= (normas[ini:fin, None] * normas[None, :] + self.shrink)
            for f in range(fin - ini):
                D[f, ini + f] = 0.0  # sin auto-similitud
                fila = D[f]
                kk = min(self.k, int((fila > 0).sum()))
                if kk == 0:
                    indptr.append(indptr[-1])
                    continue
                top = np.argpartition(-fila, kk - 1)[:kk]
                top = top[fila[top] > 0]
                indices.extend(top.tolist())
                valores.extend(fila[top].tolist())
                indptr.append(indptr[-1] + len(top))
        self.S = sp.csr_matrix(
            (np.array(valores, dtype=np.float32), np.array(indices), np.array(indptr)),
            shape=(n_u, n_u),
        )

    def _scores_usuario(self, id_lector: str) -> np.ndarray | None:
        """Score de TODOS los libros para un lector: S[u] @ X."""
        if id_lector not in self.lector_idx:
            return None
        return np.asarray((self.S[self.lector_idx[id_lector]] @ self.X).todense()).ravel()

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        if id_lector not in self.lector_idx or id_libro not in self.libro_idx:
            return self.media_global
        sims = self.S[self.lector_idx[id_lector]]                 # (1, n_u)
        columna = self.X[:, self.libro_idx[id_libro]].T.tocsr()   # (1, n_u): notas de i
        num = float(sims.multiply(columna).sum())
        puntuaron = columna.copy()
        puntuaron.data = np.ones_like(puntuaron.data)
        den = float(sims.multiply(puntuaron).sum())
        return num / den if den > 1e-8 else self.media_global

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        scores_all = self._scores_usuario(id_lector)
        if scores_all is None:
            return candidatos[:k]
        idxs = np.array([self.libro_idx.get(c, -1) for c in candidatos])
        scores = np.where(idxs >= 0, scores_all[np.clip(idxs, 0, None)], -np.inf)
        orden = np.argsort(scores)[::-1][:k]
        return [candidatos[i] for i in orden]
