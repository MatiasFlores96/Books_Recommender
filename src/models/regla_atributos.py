"""Regla sin parametros por autor (2026-11-06, experimentos/36).

Pregunta que responde: la ablacion de la seccion 4.6 muestra que el acierto del
Two-Tower en libros sin historial sale sobre todo del autor y la editorial. La
pregunta esperable del jurado es si una regla trivial, del tipo "novedades de
autores que el lector ya leyo", alcanza lo mismo sin entrenar nada.

Orden lexicografico de los candidatos:
  1. cantidad de libros del mismo autor que el lector puntuo en el
     entrenamiento;
  2. (si `niveles` lo incluye) lo mismo para la editorial;
  3. (si `niveles` lo incluye) lo mismo para el genero;
  4. el puntaje del baseline de Popularidad (promedio bayesiano, mismo `m`);
  5. desempate al azar, fijo por (semilla, lector), para que el orden de
     entrada de los candidatos no decida los empates (en catalogo completo
     los candidatos llegan en el orden del universo, sin barajar).

No tiene parametros que ajustar: la variante de `niveles` se elige en
validacion. Un lector sin historial recibe el orden de Popularidad.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.base import BaseRecommender
from src.models.popularity import PopularityRecommender

UNIVERSO_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "universo.parquet"
NIVELES_VALIDOS = ("autor", "editorial", "genero")


class ReglaAtributosRecommender(BaseRecommender):
    def __init__(self, niveles: tuple[str, ...] = ("autor",), m: int = 2000, seed: int = 42):
        assert niveles and set(niveles) <= set(NIVELES_VALIDOS), niveles
        self.niveles = tuple(niveles)
        self.m = m
        self.seed = seed
        self.popularidad = PopularityRecommender(m=m)
        self._valor: dict[str, dict[str, object]] = {}
        self._conteo: dict[str, dict[str, dict[object, int]]] = {}
        self._puntaje_pop: dict[str, float] = {}
        self._pop_sin_datos = 0.0

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        self.popularidad.fit(train)
        self._puntaje_pop = {b: self.popularidad._bayesian_avg(b) for b in self.popularidad.conteo_por_libro}
        # libro sin interacciones: el mismo valor que le da Popularidad
        self._pop_sin_datos = self.popularidad._bayesian_avg("__sin_datos__")
        meta = pd.read_parquet(UNIVERSO_PATH).set_index("id_libro")
        for nivel in self.niveles:
            valores = meta[nivel].dropna()
            self._valor[nivel] = valores.to_dict()
            con_valor = train.assign(valor=train["id_libro"].map(self._valor[nivel])).dropna(subset=["valor"])
            conteo = con_valor.groupby(["id_lector", "valor"]).size()
            por_lector: dict[str, dict[object, int]] = {}
            for (lector, v), n in conteo.items():
                por_lector.setdefault(lector, {})[v] = int(n)
            self._conteo[nivel] = por_lector

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        # la regla solo ordena; para RMSE delega en Popularidad
        return self.popularidad.predict_rating(id_lector, id_libro)

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        h = hashlib.blake2b(str(id_lector).encode(), digest_size=8).digest()
        rng = np.random.default_rng([self.seed, int.from_bytes(h, "big")])
        claves = [rng.random(len(candidatos))]
        claves.append(-np.array([self._puntaje_pop.get(c, self._pop_sin_datos) for c in candidatos]))
        for nivel in reversed(self.niveles):
            conteo = self._conteo[nivel].get(id_lector, {})
            valor = self._valor[nivel]
            claves.append(-np.array([conteo.get(valor.get(c), 0) for c in candidatos], dtype=np.int64))
        # np.lexsort ordena por la ULTIMA clave primero: autor, editorial,
        # genero, popularidad y, al final, el desempate al azar
        orden = np.lexsort(claves)[:k]
        return [candidatos[i] for i in orden]
