"""Router cold/warm: hibrido de CONMUTACION entre CF clasico y Two-Tower
(2026-09-09).

Motivacion (ver resultados.md, "curva de cruce"): CF y Two-Tower no son
mejor/peor uno que el otro, se reparten el catalogo segun cuantas
interacciones tiene el item en train. Medido sobre test, hit@10 por
segmento:

    interacciones en train:   0      1      2     3-5   6-20  21-100  100+
    CF                     0.0013 0.0047 0.0091 0.0262 0.1378 0.4250 0.6786
    Two-Tower              0.1182 0.0102 0.0137 0.0303 0.1246 0.3509 0.6190
    gana                     TT     TT     TT     TT     CF     CF     CF

El cruce esta limpio entre 5 y 6 interacciones. Este modelo puntua cada
candidato con el modelo que gana en SU segmento: Two-Tower si el libro
tiene <= `umbral` interacciones en train, CF si tiene mas.

A diferencia del hibrido lineal de `hybrid.py` (que promedia scores y no
le gana a CF en ningun punto), aca no se mezclan escalas: se elige una
fuente por item. Igual hace falta normalizar, porque los dos rankings
tienen que convivir en una sola lista -- se usa **rango percentil dentro
del set de candidatos** (mas robusto que min-max: no lo mueve un outlier,
y es invariante a transformaciones monotonas del score, que es lo unico
que importa para rankear).

El umbral NO es informacion de test: el conteo de interacciones en train
de cada libro se conoce en tiempo de inferencia. El router es desplegable.
"""

import numpy as np
import pandas as pd

from src.models.base import BaseRecommender
from src.models.cf_classic import CFClassicRecommender
from src.models.two_tower import TwoTowerRecommender

# <= UMBRAL interacciones en train -> Two-Tower; > UMBRAL -> CF.
# Elegido en validacion (2026-09-09): la curva de cruce de hit@10 se da entre
# 5 y 6, pero el optimo del router completo esta en 10 (NDCG 0.4243 vs 0.4229
# con 5 y 0.4223 con 15) -- conviene cederle al Two-Tower un poco mas de rango
# del que gana item a item, porque tambien ordena mejor DENTRO del segmento
# frio. Barrido 0/5/10/15/20/30/50: muy plano entre 0 y 30, cae en 50.
UMBRAL_DEFAULT = 10


class RouterRecommender(BaseRecommender):
    def __init__(
        self,
        umbral: int = UMBRAL_DEFAULT,
        modo: str = "switch",
        peso_cf: float = 0.5,
        cf: CFClassicRecommender | None = None,
        tt: TwoTowerRecommender | None = None,
        seed: int = 42,
    ):
        """`cf`/`tt` ya entrenados se reusan tal cual (util para no reentrenar
        en los barridos de umbral); si no se pasan, se crean con la config
        final de cada uno.

        `modo`: "switch" = conmutacion por segmento (el router propiamente
        dicho). "fusion" = promedio ponderado de los percentiles de los dos
        modelos, SIN mirar el segmento -- es el CONTROL: si "fusion" empata
        con "switch", la ganancia no viene de conmutar sino de ensamblar dos
        rankings complementarios, y hay que decirlo asi."""
        assert modo in ("switch", "fusion"), modo
        self.umbral = umbral
        self.modo = modo
        self.peso_cf = peso_cf
        self.seed = seed
        self.cf = cf
        self.tt = tt
        self.pop: dict[str, int] = {}
        self.media_global = 0.0

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        self.media_global = float(train["rating"].mean())
        self.pop = train.groupby("id_libro").size().to_dict()
        if self.cf is None:
            self.cf = CFClassicRecommender(seed=self.seed)
            self.cf.fit(train)
        if self.tt is None:
            self.tt = TwoTowerRecommender(
                content_source="resumen", use_genero=True, use_autor=True,
                n_negativos=8, cs_drop=0.3, emb_dim=128, epochs=5, seed=self.seed,
            )
            self.tt.fit(train)

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        """Regresion: el router es una decision de RANKING (que modelo ordena
        mejor cada segmento), no de calibracion de rating -- para RMSE se
        delega en CF, que es el mejor de los dos en esa metrica."""
        return self.cf.predict_rating(id_lector, id_libro)

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        cf_rank = self._percentil_modelo(self.cf, id_lector, candidatos)
        tt_rank = self._percentil_modelo(self.tt, id_lector, candidatos)

        if self.modo == "fusion":
            scores = self.peso_cf * cf_rank + (1 - self.peso_cf) * tt_rank
        else:
            usa_tt = np.array(
                [self.pop.get(c, 0) <= self.umbral for c in candidatos], dtype=bool
            )
            scores = np.where(usa_tt, tt_rank, cf_rank)

        orden = np.argsort(scores)[::-1][:k]
        return [candidatos[i] for i in orden]

    def _percentil_modelo(self, modelo, id_lector: str, candidatos: list[str]) -> np.ndarray:
        """Convierte el ranking del modelo en percentiles alineados al orden de
        `candidatos`. Se usa rank_topk (la interfaz publica del modelo), asi
        que cada submodelo aplica su propia logica de cold-start/fallback."""
        ranking = modelo.rank_topk(id_lector, candidatos, k=len(candidatos))
        posicion = {c: i for i, c in enumerate(ranking)}
        # mejor posicion (0) -> percentil 1.0
        n = len(candidatos)
        return np.array(
            [1.0 - posicion.get(c, n - 1) / max(n - 1, 1) for c in candidatos]
        )
