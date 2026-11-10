"""Hibrido CF + Content-based (idea propuesta por Matt, 2026-09-08):
combinacion lineal ponderada por `alpha` de las predicciones de rating de
ambos sub-modelos ya existentes.

Por que combinar rating predicho y no similaridad/producto punto crudo: CF
"puro" para ranking usa ALS (implicit), cuyo producto punto vive en una
escala arbitraria de espacio latente, no comparable directamente con la
similaridad coseno de content_based.py -- habria que normalizar dos escalas
distintas por usuario. En cambio, `CFClassicRecommender.predict_rating`
(SVD, surprise) y `ContentBasedRecommender.predict_rating` (promedio
ponderado por similaridad) devuelven AMBOS un rating calibrado en la misma
escala 1-10 -- la combinacion lineal es directa, sin normalizacion ad-hoc.
Se usa ese mismo score tanto para RMSE/MAE como para rank_topk (a diferencia
de CF/Two-Tower, que separan el backend de regresion del de ranking).

alpha=1.0 -> CF puro, alpha=0.0 -> content-based puro.

`rank_mode` para `rank_topk` (`predict_rating`/RMSE siempre usa SVD, no hay
ambiguedad de escala ahi):
- "rating" (default): el blend de arriba, en escala 1-10.
- "als": usa el backend ALS de CF (`cf_classic.py`, el que de verdad se usa
  para rankear en el resto de la tesis -- SVD es mas debil para ranking, esta
  optimizado para RMSE) en vez de SVD. ALS vive en una escala de espacio
  latente arbitraria, no comparable a un rating 1-10 -- se normaliza min-max
  por fila (dentro del set de candidatos de ESE lector) antes de combinar,
  igual que el score de contenido. Mas fiel al CF que realmente se reporta
  en el resto del documento.
"""

import numpy as np
import pandas as pd

from src.models.base import BaseRecommender
from src.models.cf_classic import CFClassicRecommender
from src.models.content_based import ContentBasedRecommender


def _minmax_por_fila(scores: np.ndarray, validos: np.ndarray) -> np.ndarray:
    """Normaliza a [0,1] solo los scores validos. Los no validos van a -1
    (SIEMPRE por debajo de cualquier valido, que vive en [0,1]) -- no a 0,
    que empataria con el peor item valido de la fila (el minimo de cada fila
    normaliza justo a 0) y los mezclaria en el ranking por el orden de
    entrada, el mismo tipo de sesgo que se encontro y arreglo en
    evaluator.py (ver resultados.md, 2026-09-08)."""
    out = np.full_like(scores, -1.0, dtype=np.float64)
    if validos.sum() > 1:
        lo, hi = scores[validos].min(), scores[validos].max()
        out[validos] = (scores[validos] - lo) / (hi - lo) if hi > lo else 0.5
    elif validos.sum() == 1:
        out[validos] = 0.5
    return out


class HybridRecommender(BaseRecommender):
    def __init__(
        self,
        alpha: float = 0.5,
        content_source: str = "resumen",
        rank_mode: str = "rating",
        svd_factors: int = 50,
        svd_reg_all: float = 0.1,
        als_factors: int = 10,
        als_regularization: float = 0.05,
        criticas_variant: str = "final",
        cb_ranking: str = "rating",
        cb_pesos_atributos: dict | None = None,
        seed: int = 42,
    ):
        """`cb_ranking` (2026-09-23): que puntaje de content-based entra a la
        mezcla al rankear. "rating" (default, el de las corridas previas) es la
        nota predicha; "perfil" es la similitud al perfil del lector, el
        content-based de la configuracion final (CONFIG_FINAL). Con "rating"
        la mezcla se media contra un content-based distinto del reportado.

        `cb_pesos_atributos` (2026-11-06): los pesos de autor, editorial y
        genero del content-based (ver ContentBasedRecommender); None = solo el
        resumen, como en las corridas previas."""
        assert 0.0 <= alpha <= 1.0, alpha
        assert rank_mode in ("rating", "als"), rank_mode
        self.alpha = alpha
        self.rank_mode = rank_mode
        self.cf = CFClassicRecommender(
            svd_factors=svd_factors, svd_reg_all=svd_reg_all,
            als_factors=als_factors, als_regularization=als_regularization, seed=seed,
        )
        self.cb = ContentBasedRecommender(
            content_source=content_source, criticas_variant=criticas_variant, ranking=cb_ranking,
            pesos_atributos=cb_pesos_atributos,
        )

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        self.cf.fit(train)
        self.cb.fit(train)

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        return (
            self.alpha * self.cf.predict_rating(id_lector, id_libro)
            + (1 - self.alpha) * self.cb.predict_rating(id_lector, id_libro)
        )

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        # para_ranking=True: los candidatos que content_based no puede puntuar
        # van al fondo, no al promedio global (ver content_based._scores).
        if self.rank_mode == "als" and id_lector not in self.cf.lector_idx:
            # lector sin ninguna interaccion en train (CF no tiene vector
            # de usuario) -- por construccion (ambos submodelos fitean
            # sobre el mismo `train`) content-based tampoco tiene senal
            # real para el. Mismo fallback que cf_classic.rank_topk: sin
            # reordenar, no un empate arbitrario via argsort.
            return candidatos[:k]

        # con ranking="perfil", content-based solo usa la similitud al perfil
        # cuando se le pide el puntaje de ranking (para_ranking=True)
        cb_scores = self.cb._scores(id_lector, candidatos, para_ranking=self.cb.ranking == "perfil")

        if self.rank_mode == "als":
            user_vec = self.cf.als.user_factors[self.cf.lector_idx[id_lector]]
            idxs_cand = np.array([self.cf.libro_idx.get(c, -1) for c in candidatos])
            validos = idxs_cand >= 0
            raw = np.where(
                validos,
                [user_vec @ self.cf.als.item_factors[i] if i >= 0 else 0.0 for i in idxs_cand],
                0.0,
            )
            cf_norm = _minmax_por_fila(raw, validos)
            # los candidatos que content_based no puede puntuar se marcan como
            # invalidos (van a -1, al fondo), igual que del lado de CF -- si se
            # los dejara con `media_global` quedarian en el MEDIO del ranking
            # sin que el modelo haya discriminado nada (ver content_based._scores).
            validos_cb = np.array([c in self.cb.libro_idx for c in candidatos], dtype=bool)
            cb_norm = _minmax_por_fila(cb_scores, validos_cb)
            scores = self.alpha * cf_norm + (1 - self.alpha) * cb_norm
        else:
            # content_based._scores esta vectorizado sobre toda la lista de
            # candidatos de una -- llamar a predict_rating() candidato por
            # candidato ahi adentro recalcularia la misma matriz de
            # similaridad una vez por candidato. cf.predict_rating
            # (surprise/SVD) no tiene una version vectorizada equivalente,
            # se deja por candidato.
            cf_scores = np.array([self.cf.predict_rating(id_lector, c) for c in candidatos])
            scores = self.alpha * cf_scores + (1 - self.alpha) * cb_scores

        orden = np.argsort(scores)[::-1][:k]
        return [candidatos[i] for i in orden]
