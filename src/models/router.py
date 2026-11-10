"""Router cold/warm: hibrido de CONMUTACION entre CF clasico y Two-Tower
(2026-09-09).

CONFIGURACION FINAL (2026-11-08, CONFIG_FINAL["router"] en config_final.py):
modo "mixto" con umbral 0 y peso_cf 0.5. Los libros SIN interacciones en train
los ordena el Two-Tower solo y, en el resto, se promedian los percentiles de CF
(ALS) y del Two-Tower. Lo que sigue describe el modo "switch" (conmutacion
pura con umbral 10), que fue el hibrido hasta la v9 y hoy es uno de los
controles del experimento 10; sus numeros son de esa epoca.

Motivacion: CF y Two-Tower no son mejor/peor uno que el otro, se reparten el
catalogo segun cuanta evidencia colaborativa tiene el item. Medido sobre test,
hit@10 por segmento -- REGENERAR con `experimentos/15_curva_de_cruce.py`, que
escribe `resultados/curva_de_cruce.csv`; los valores de abajo son una copia de
lectura y envejecen si cambia la configuracion de los modelos (paso: esta tabla
estuvo con numeros del Two-Tower pre-`autor`/`editorial` hasta el 2026-09-17):

    interacciones en train:   0      1      2     3-5   6-20  21-100   101+
    filas de test:          4249   1211    831   1661   3208   3828   2879
    CF                     0.0015 0.0039 0.0080 0.0241 0.1403 0.4308 0.6767
    Two-Tower              0.2000 0.0085 0.0265 0.0458 0.1399 0.3324 0.5904
    gana                     TT     TT     TT     TT   empate   CF     CF

El cruce cae entre "3-5" y "6-20", donde los dos empatan (0.1403 vs 0.1399).
Este modelo puntua cada candidato con el modelo que gana en SU segmento:
Two-Tower si el libro tiene <= `umbral` interacciones en train, CF si tiene mas.

OJO al leer esa tabla junto con la del router: **el router NO es el maximo de
cada segmento** (0.1527 en el segmento frio contra 0.2000 del Two-Tower solo, y
0.1056 en 6-20 contra ~0.14 de ambos). No es un error: los percentiles se
calculan DENTRO del conjunto de candidatos, asi que un libro frio puntuado por
el Two-Tower compite contra libros calidos puntuados por CF, y puede perder su
lugar aunque en un ranking puro del Two-Tower lo hubiera conservado. Conmutar
tiene un costo de coherencia; el router gana en AGREGADO porque el canje le
resulta favorable (resigna ~0.047 en el segmento frio y recupera +0.043 y
+0.068 en los dos calidos, que juntos pesan mas). Esto explica por que su
ventaja sobre el Two-Tower es chica e inconsistente.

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
# Elegido en validacion; re-verificado el 2026-09-16 con el Two-Tower actual
# (`experimentos/11_umbral_router.py` -> `resultados/umbral_router.csv`):
#
#     umbral:   0      5     10     20     30     50    100
#     NDCG:  0.4262 0.4266 0.4269 0.4286 0.4290 0.4266 0.4209
#
# El maximo esta en 30, pero supera a 10 por +0.0021: por debajo del ruido
# entre corridas (~0.003), asi que no se adopta. La curva es plana entre 0 y 50
# y converge al Two-Tower puro con umbral alto, como corresponde.
#
# Dato que conviene tener presente: con umbral=0 -- enrutar SOLO los items sin
# ninguna interaccion -- ya se captura el 89% de la ganancia sobre CF. El aporte
# no depende de haber acertado el umbral, sino de separar el caso estructural.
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
        entrenar_svd: bool = True,
        **tt_overrides,
    ):
        """`cf`/`tt` ya entrenados se reusan tal cual (util para no reentrenar
        en los barridos de umbral); si no se pasan, se crean con la config
        final de cada uno.

        `modo`: "switch" = conmutacion por segmento (el router propiamente
        dicho). "fusion" = promedio ponderado de los percentiles de los dos
        modelos, SIN mirar el segmento -- es el CONTROL: si "fusion" empata
        con "switch", la ganancia no viene de conmutar sino de ensamblar dos
        rankings complementarios, y hay que decirlo asi.

        "mixto" (2026-11-08, experimento 41): conmuta en los libros con hasta
        `umbral` interacciones (Two-Tower solo, como "switch") y en el resto
        promedia los percentiles de ambos con `peso_cf`. La fusion tiene el
        mayor acierto en los libros con historial (Tabla 4.11) y la conmutacion
        conserva los libros nuevos: este modo junta las dos cosas."""
        assert modo in ("switch", "fusion", "mixto"), modo
        self.umbral = umbral
        self.modo = modo
        self.peso_cf = peso_cf
        self.seed = seed
        self.cf = cf
        self.tt = tt
        # entrenar_svd (2026-11-06): la tesis describe al hibrido como ALS +
        # Two-Tower, que solo ordena; su prediccion de puntuaciones (delegada
        # en el SVD de cf_classic) nunca se reporto. Con False, el ALS interno
        # se entrena sin SVD, como lo mide el experimento 14; el ranking no
        # cambia y predict_rating devuelve la media global. El default
        # conserva lo que produjo las tablas publicadas.
        self.entrenar_svd = entrenar_svd
        # overrides para el Two-Tower interno (ej. use_editorial=True), encima
        # de la config final -- mismo mecanismo que crear_modelo.
        self.tt_overrides = tt_overrides
        self.pop: dict[str, int] = {}
        self.media_global = 0.0

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        self.media_global = float(train["rating"].mean())
        self.pop = train.groupby("id_libro").size().to_dict()
        # Los submodelos se construyen desde config_final, NO con parametros
        # escritos a mano (2026-09-14). Estaban hardcodeados con epochs=5 y
        # quedaron desincronizados cuando la config final del Two-Tower paso a
        # epochs=10: la fila del router de la tabla maestra corria con un
        # Two-Tower adentro peor entrenado que el de su propia fila. Import
        # diferido para no crear un ciclo config_final <-> router.
        from src.config_final import crear_modelo

        if self.cf is None:
            self.cf = crear_modelo("cf_classic", seed=self.seed, entrenar_svd=self.entrenar_svd)
            self.cf.fit(train)
        if self.tt is None:
            self.tt = crear_modelo("two_tower", seed=self.seed, **self.tt_overrides)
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
        elif self.modo == "mixto":
            usa_tt = np.array(
                [self.pop.get(c, 0) <= self.umbral for c in candidatos], dtype=bool
            )
            scores = np.where(usa_tt, tt_rank, self.peso_cf * cf_rank + (1 - self.peso_cf) * tt_rank)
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
