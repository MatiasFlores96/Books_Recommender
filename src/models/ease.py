"""EASE (Steck, WWW 2019): "Embarrassingly Shallow Autoencoders for Sparse Data".

Un modelo lineal item-item con solucion cerrada:

    B = argmin ||X - XB||^2 + lambda ||B||^2   sujeto a  diag(B) = 0
    B = I - P diag(1/diag(P)),   con  P = (X^T X + lambda I)^-1

El score de un lector es x_u B: una combinacion de las filas de B de los libros
que leyo. A diferencia de item-kNN, los pesos item-item no son una similitud
elegida a mano sino la solucion de una regresion que predice cada libro a
partir de todos los demas. En la literatura es de las baselines mas fuertes
para top-N, con una fraccion del costo de un modelo neuronal.

Costo, y como se lo hace entrar en esta maquina: P es densa de n x n, con
n = 46.049 libros en train (8,5 GB en float32). Se arma X^T X por bloques sobre
una matriz ya preasignada en orden Fortran, y se invierte EN EL LUGAR con
Cholesky de LAPACK (spotrf + spotri). El orden Fortran no es un detalle: si se
le pasa a LAPACK una matriz en orden C, f2py hace una copia y la memoria se
duplica (17 GB). Medido en esta maquina: ~3,5 min para n = 46.049.

B no se materializa. Como P es simetrica, el score del candidato i para el
lector u es  -sum_{j en u} x_uj P[j, i] / P[i, i],  lo mismo que (x_u B)_i.

Libro sin interacciones en train -> sin fila en X -> -inf (igual que CF). Lector
nunca visto -> orden de entrada (igual que el resto de los personalizados).
No predice notas: predict_rating devuelve la media global.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import lapack

from src.models.base import BaseRecommender

BLOQUE = 2048  # columnas por bloque al armar X^T X


class EASERecommender(BaseRecommender):
    def __init__(self, lambda_: float = 500.0, valores: str = "binario", seed: int = 42):
        """`valores`: "binario" (el EASE original, implicito: leyo / no leyo) o
        "rating" (la nota como valor de X). `seed` no se usa -- EASE es
        deterministico --, se acepta para que todos los modelos compartan la
        misma firma."""
        assert valores in ("binario", "rating"), valores
        self.lambda_ = float(lambda_)
        self.valores = valores
        self.seed = seed
        self.media_global = 0.0
        self.lector_idx: dict[str, int] = {}
        self.libro_idx: dict[str, int] = {}
        self.P: np.ndarray | None = None
        self.diag: np.ndarray | None = None
        self._hist: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        self.media_global = float(train["rating"].mean())
        lectores = train["id_lector"].unique()
        libros = train["id_libro"].unique()
        self.lector_idx = {u: i for i, u in enumerate(lectores)}
        self.libro_idx = {b: i for i, b in enumerate(libros)}
        n = len(libros)

        filas = train["id_lector"].map(self.lector_idx).to_numpy()
        cols = train["id_libro"].map(self.libro_idx).to_numpy()
        vals = (np.ones(len(train), dtype=np.float32) if self.valores == "binario"
                else train["rating"].to_numpy(dtype=np.float32))
        X = sp.csc_matrix((vals, (filas, cols)), shape=(len(lectores), n), dtype=np.float32)

        # X^T X por bloques de columnas, directo sobre la matriz preasignada en
        # orden Fortran (el que usa LAPACK): ninguna copia de n x n en el camino.
        G = np.empty((n, n), dtype=np.float32, order="F")
        XT = X.T.tocsr()
        for ini in range(0, n, BLOQUE):
            fin = min(ini + BLOQUE, n)
            G[:, ini:fin] = (XT @ X[:, ini:fin]).toarray()
        G[np.diag_indices(n)] += self.lambda_

        c, info = lapack.spotrf(G, lower=0, overwrite_a=1, clean=0)
        if info != 0:
            raise np.linalg.LinAlgError(f"Cholesky fallo (info={info}): subir lambda_")
        P, info = lapack.spotri(c, lower=0, overwrite_c=1)
        if info != 0:
            raise np.linalg.LinAlgError(f"inversion fallo (info={info})")
        # Si LAPACK hubiera copiado la matriz, la memoria se duplica (17 GB):
        # mejor fallar aca que quedarse sin RAM en la corrida larga.
        assert np.shares_memory(P, G), "LAPACK copio la matriz: no se invirtio en el lugar"
        del G, c
        # spotri deja la inversa en el triangulo superior; el inferior tiene
        # restos de la factorizacion. Se completa por simetria, por bloques.
        for ini in range(0, n, BLOQUE):
            fin = min(ini + BLOQUE, n)
            if ini:
                P[ini:fin, :ini] = P[:ini, ini:fin].T
            bloque = P[ini:fin, ini:fin]
            P[ini:fin, ini:fin] = np.triu(bloque) + np.triu(bloque, 1).T
        self.P = P
        self.diag = np.diag(P).copy()

        Xr = X.tocsr()
        self._hist = {
            u: (Xr.indices[Xr.indptr[i]:Xr.indptr[i + 1]].copy(),
                Xr.data[Xr.indptr[i]:Xr.indptr[i + 1]].copy())
            for u, i in self.lector_idx.items()
        }

    def _scores(self, id_lector: str, candidatos: list[str]) -> np.ndarray:
        idx_hist, val_hist = self._hist[id_lector]
        idxs = np.array([self.libro_idx.get(c, -1) for c in candidatos])
        ok = idxs >= 0
        scores = np.full(len(candidatos), -np.inf, dtype=np.float32)
        if ok.any() and len(idx_hist):
            cand = idxs[ok]
            sub = self.P[np.ix_(idx_hist, cand)]                  # (|historial|, |candidatos|)
            sub[idx_hist[:, None] == cand[None, :]] = 0.0          # B[i, i] = 0
            scores[ok] = -(val_hist @ sub) / self.diag[cand]
        return scores

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        """EASE ordena, no predice notas: devuelve la media global (su RMSE
        es el de no personalizar, y no se compara con los de regresion)."""
        return self.media_global

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        if id_lector not in self.lector_idx:
            return candidatos[:k]
        scores = self._scores(id_lector, candidatos)
        orden = np.argsort(scores)[::-1][:k]
        return [candidatos[i] for i in orden]
