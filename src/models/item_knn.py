"""Item-kNN colaborativo (vecinos mas cercanos item-item).

Por que esta baseline y no otra: Dacrema, Cremonesi & Jannach (RecSys 2019),
"Are we really making much progress? A worrying analysis of recent neural
recommendation approaches", mostro que baselines simples bien tuneadas --
item-kNN en primer lugar -- le ganan a la mayoria de los modelos neuronales
publicados cuando se las tunea con el mismo esfuerzo. Es LA comparacion que
un jurado del area va a pedir frente a un Two-Tower, y su ausencia seria el
flanco mas facil de atacar. Se agrega con el mismo protocolo y el mismo
esfuerzo de tuning que el resto (train_tune/validation, nunca test).

Formulacion estandar (la de ese paper):
    sim(i,j) = <x_i, x_j> / (||x_i|| * ||x_j|| + shrink)
donde x_i es la columna del item i en la matriz usuario-item. `shrink`
penaliza similitudes calculadas sobre pocas co-ocurrencias (dos items que
comparten un solo usuario dan coseno 1 sin `shrink`). Se conservan los `k`
vecinos mas similares por item y se descarta el resto (la diagonal tambien).

Score de ranking: score(u,i) = suma sobre j en el perfil de u de
sim(i,j) * r_uj -- ponderado por el rating, no binario.
predict_rating: la misma suma normalizada por la suma de similitudes, para
que quede en la escala 1-10 (mismo criterio que content_based.py).
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.models.base import BaseRecommender

BLOQUE = 512  # items por bloque al calcular la matriz de similitud


class ItemKNNRecommender(BaseRecommender):
    def __init__(self, k: int = 100, shrink: float = 100.0, seed: int = 42):
        self.k = k
        self.shrink = shrink
        self.seed = seed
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

        Xc = self.X.tocsc()
        normas = np.sqrt(np.asarray(Xc.multiply(Xc).sum(axis=0)).ravel()) + 1e-8

        # Similitud item-item por bloques: la matriz densa completa serian
        # ~46k x 46k (8 GB), pero solo hacen falta los top-k por fila.
        indptr, indices, valores = [0], [], []
        for ini in range(0, n_i, BLOQUE):
            fin = min(ini + BLOQUE, n_i)
            # producto punto crudo del bloque contra todos los items
            D = np.asarray((Xc[:, ini:fin].T @ Xc).todense(), dtype=np.float32)
            D /= (normas[ini:fin, None] * normas[None, :] + self.shrink)
            for f in range(fin - ini):
                D[f, ini + f] = 0.0  # sin auto-similitud
                fila = D[f]
                kk = min(self.k, (fila > 0).sum())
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
            shape=(n_i, n_i),
        )

    def _scores_usuario(self, id_lector: str) -> np.ndarray | None:
        """Score de TODOS los items para un lector: S @ r_u."""
        if id_lector not in self.lector_idx:
            return None
        r_u = self.X[self.lector_idx[id_lector]].T  # (n_items, 1) sparse
        return np.asarray((self.S @ r_u).todense()).ravel()

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        """Promedio ponderado por similitud (escala 1-10). Lector o libro
        nunca visto -> promedio global, igual que CF/content-based."""
        if id_lector not in self.lector_idx or id_libro not in self.libro_idx:
            return self.media_global
        i = self.libro_idx[id_libro]
        u = self.lector_idx[id_lector]
        sims = self.S[i]
        perfil = self.X[u]
        num = float((sims.multiply(perfil)).sum())
        # denominador: similitudes de los vecinos que el lector efectivamente puntuo
        vistos = perfil.copy()
        vistos.data = np.ones_like(vistos.data)
        den = float((sims.multiply(vistos)).sum())
        return num / den if den > 1e-8 else self.media_global

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        """Item nunca visto en train -> sin vecinos, va al fondo (-inf), igual
        que CF clasico: kNN colaborativo no puede decir nada de un item sin
        interacciones."""
        scores_all = self._scores_usuario(id_lector)
        if scores_all is None:
            return candidatos[:k]
        idxs = np.array([self.libro_idx.get(c, -1) for c in candidatos])
        scores = np.where(idxs >= 0, scores_all[np.clip(idxs, 0, None)], -np.inf)
        orden = np.argsort(scores)[::-1][:k]
        return [candidatos[i] for i in orden]
