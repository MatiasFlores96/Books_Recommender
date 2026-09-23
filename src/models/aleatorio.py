"""Referencia aleatoria: el piso contra el que se lee cualquier otro modelo.

Baraja los candidatos por su cuenta, con un RNG que depende de (semilla,
lector): es aleatorio y reproducible. No alcanza con devolver el orden de
entrada. El protocolo muestreado ya baraja los candidatos, pero el de catalogo
completo los pasa en el orden del universo, que viene del scraping y esta
correlacionado con la popularidad. Devolver ese orden daba un recall 10 veces
mayor que el azar (0,0025 contra 0,0002), es decir, "los primeros 10 libros del
catalogo", no un ranking aleatorio (2026-09-22).

predict_rating devuelve la media global: su RMSE es el de no usar ninguna
informacion.
"""

import hashlib

import numpy as np
import pandas as pd

from src.models.base import BaseRecommender


class AleatorioRecommender(BaseRecommender):
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.media_global = 0.0

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        self.media_global = float(train["rating"].mean())

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        return self.media_global

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        h = hashlib.blake2b(str(id_lector).encode(), digest_size=8).digest()
        rng = np.random.default_rng([self.seed, int.from_bytes(h, "big"), 7])
        orden = rng.permutation(len(candidatos))[:k]
        return [candidatos[i] for i in orden]
