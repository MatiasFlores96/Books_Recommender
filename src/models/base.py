"""Interfaz comun para todos los modelos de recomendacion.

Cada modelo (popularidad, CF, content-based, neural CF, two-tower) implementa
esta interfaz para que evaluator.py pueda medirlos a todos de la misma forma,
sin reimplementar evaluacion por modelo.
"""

from abc import ABC, abstractmethod

import pandas as pd


class BaseRecommender(ABC):
    @abstractmethod
    def fit(self, train: pd.DataFrame, config: dict) -> None:
        """Entrena el modelo sobre las interacciones de train.

        train: DataFrame con columnas [id_lector, id_libro, rating, fecha].
        """

    @abstractmethod
    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        """Predice el rating (escala 1-10) que un lector le daria a un libro."""

    @abstractmethod
    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        """Ordena una lista de id_libro candidatos por relevancia para el lector,
        devuelve los top-k id_libro."""
