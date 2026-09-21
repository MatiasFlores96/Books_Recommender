"""Baseline de popularidad (plan, seccion 6.1):
- variante regresion: promedio de rating por libro (fallback: promedio global).
- variante ranking: Bayesian average estilo IMDB -- penaliza libros con pocas
  valoraciones aunque tengan un promedio alto (un libro con una sola
  valoracion de 10 no deberia ganarle a uno con 500 valoraciones de 9).
"""

import pandas as pd

from src.models.base import BaseRecommender


class PopularityRecommender(BaseRecommender):
    def __init__(self, m: int = 2000):
        self.m = m  # peso del prior en el Bayesian average (tuneado 2026-09-13)
        self.media_por_libro: dict[str, float] = {}
        self.conteo_por_libro: dict[str, int] = {}
        self.media_global: float = 0.0

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        stats = train.groupby("id_libro")["rating"].agg(["mean", "count"])
        self.media_por_libro = stats["mean"].to_dict()
        self.conteo_por_libro = stats["count"].to_dict()
        self.media_global = float(train["rating"].mean())

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        return self.media_por_libro.get(id_libro, self.media_global)

    def _bayesian_avg(self, id_libro: str) -> float:
        v = self.conteo_por_libro.get(id_libro, 0)
        r = self.media_por_libro.get(id_libro, self.media_global)
        m, c = self.m, self.media_global
        if v + m == 0:  # m=0 y libro sin valoraciones -> sin evidencia
            return c
        return (v / (v + m)) * r + (m / (v + m)) * c

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        return sorted(candidatos, key=self._bayesian_avg, reverse=True)[:k]
