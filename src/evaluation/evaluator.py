"""Corre un modelo entrenado (BaseRecommender) contra un split de test y
devuelve un dict de metricas (metrics.py) -- la misma funcion para todos los
modelos (plan, seccion 8.2).

Ranking: por costo computacional (universo de ~50k libros), se rankean los
positivos del usuario contra una muestra de negativos en vez del catalogo
completo (plan, seccion 6/discusion con Matt 2026-08-31) -- full-catalog
ranking queda como validacion de robustez mas adelante, no en el dia a dia.
"""

import hashlib

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    average_precision_at_k,
    hit_rate_at_k,
    mae,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    rmse,
)

K = 10
N_NEGATIVOS = 100
SEED = 42


def evaluate(
    model,
    test: pd.DataFrame,
    universo_libros: list[str],
    train_libros: set[str] | None = None,
    k: int = K,
    n_negativos: int = N_NEGATIVOS,
    seed: int = SEED,
    train: pd.DataFrame | None = None,
    relevancia_minima: float | None = None,
) -> dict:
    """`relevancia_minima` (2026-11-06): si se pasa, solo cuentan como
    relevantes los libros de test con puntuacion >= ese valor. Los demas libros
    de test siguen en la lista de candidatos (los candidatos y los negativos
    son exactamente los mismos que sin el parametro), pero no suman como
    acierto: funcionan como libros que el lector leyo y no le gustaron. Los
    lectores sin ningun libro relevante quedan fuera de los promedios. Mide si
    el modelo ubica arriba los libros que le gustaron al lector y no solo los
    que leyo (experimentos/35). Con None, nada cambia.

    `train_libros`: set de id_libro vistos en train -- si se pasa, se
    agregan metricas segmentadas cold-start (libro sin interacciones en
    train) vs warm-start (plan, seccion 6.1: H2/H3 comparan justo este
    comportamiento, se diluye si solo se mira el agregado).

    `train`: interacciones de entrenamiento -- si se pasa, los libros que el
    lector YA puntuo en train se excluyen del pool de negativos (practica
    estandar: un modelo que memoriza los rankea alto y se lo penalizaria por
    "recomendar" algo que el usuario ya leyo). 2026-09-09: sin esto, el 0,33%
    de los negativos (22% de los usuarios con al menos uno) eran libros ya
    leidos -- efecto chico y simetrico entre modelos, pero corregido. Si se
    pasa `train` y no `train_libros`, este ultimo se deriva."""
    universo_arr = np.array(universo_libros)

    historial: dict[str, set[str]] = {}
    if train is not None:
        historial = train.groupby("id_lector")["id_libro"].apply(set).to_dict()
        if train_libros is None:
            train_libros = set(train["id_libro"].unique())

    # -- rating prediction --
    y_true = test["rating"].to_numpy(dtype=float)
    y_pred = np.array(
        [model.predict_rating(r.id_lector, r.id_libro) for r in test.itertuples()]
    )

    resultado = {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
    }

    if train_libros is not None:
        es_cold = ~test["id_libro"].isin(train_libros).to_numpy()
        if es_cold.any():
            resultado["rmse_cold"] = rmse(y_true[es_cold], y_pred[es_cold])
            resultado["mae_cold"] = mae(y_true[es_cold], y_pred[es_cold])
        if (~es_cold).any():
            resultado["rmse_warm"] = rmse(y_true[~es_cold], y_pred[~es_cold])
            resultado["mae_warm"] = mae(y_true[~es_cold], y_pred[~es_cold])

    # -- ranking (positivos del usuario + negativos sampleados) --
    ndcgs, recalls = [], []
    # 2026-09-14: metricas de ranking adicionales. Se agregan ACA y no en un
    # script aparte para no tener dos implementaciones del mismo protocolo de
    # candidatos (ver docstring de metrics.py). Son claves nuevas: nada de lo
    # que ya devolvia evaluate() cambia.
    precisions, hits, rrs, aps = [], [], [], []
    aciertos_por_item: list = []
    hits_cold, hits_warm = [], []
    for id_lector, grupo in test.groupby("id_lector"):
        # RNG POR USUARIO, derivado de (seed, id_lector) con un hash estable.
        # 2026-09-10: antes habia un unico flujo de RNG consumido en el orden
        # del groupby, asi que la muestra de negativos de cada lector dependia
        # del ORDEN de iteracion: al seudonimizar los id_lector (que cambia ese
        # orden) se movian las metricas de todos los modelos, incluso las de
        # Popularidad, que ni usa el id del lector para puntuar. Con un RNG por
        # usuario, los negativos dependen solo de (seed, lector) y la
        # evaluacion es invariante al orden de las filas. NO al renombrado:
        # renombrar a un lector cambia SUS negativos, asi que otro juego de
        # seudonimos da otra muestra (medido 2026-09-21, misma semilla:
        # +0,0064 de NDCG@10 en Popularidad, -0,0031 en CF). Por eso
        # anonimizar.py reproduce exactamente los seudonimos publicados.
        # blake2b y no hash(): el hash de strings de Python cambia entre
        # procesos salvo que se fije PYTHONHASHSEED.
        h = hashlib.blake2b(str(id_lector).encode(), digest_size=8).digest()
        rng = np.random.default_rng([seed, int.from_bytes(h, "big")])

        positivos = dict(zip(grupo["id_libro"], grupo["rating"]))
        excluidos = list(positivos) + list(historial.get(id_lector, ()))
        pool_negativos = np.setdiff1d(universo_arr, excluidos, assume_unique=False)
        n_neg = min(n_negativos, len(pool_negativos))
        negativos = rng.choice(pool_negativos, size=n_neg, replace=False)
        # Orden CANONICO antes de barajar: sin el `sorted`, el orden de la
        # lista dependia de como venian las filas del lector en el DataFrame,
        # asi que reordenar el test movia las metricas. Con el orden canonico
        # + el rng por usuario, la lista de candidatos queda determinada por
        # (seed, lector) y nada mas.
        candidatos = sorted(set(positivos) | set(negativos))
        # 2026-09-08: sin este shuffle, los positivos quedan siempre PRIMERO
        # en la lista (se concatenan antes que los negativos) -- para
        # cualquier modelo que no pueda puntuar un item (cold-start: CF,
        # Neural CF, Two-Tower sin contenido), el fallback de `rank_topk`
        # (ranking puntuado + "faltantes" en su orden de entrada) terminaba
        # poniendo al positivo cold SIEMPRE primero entre los no puntuados,
        # nunca al azar -- inflaba hitrate@10_cold de forma artificial y
        # deterministica (confirmado: dos modelos sin señal de contenido,
        # Neural CF y Two-Tower `content_source=None`, daban el mismo
        # 0.0812 exacto en train_tune/validation, imposible si fuera señal
        # real del modelo). Shuffle rompe la correlacion posicion<->positivo.
        rng.shuffle(candidatos)

        ranking = model.rank_topk(id_lector, candidatos, k=len(candidatos))
        if relevancia_minima is not None:
            # despues de armar los candidatos: el filtro no toca el RNG ni la
            # lista, solo que libros cuentan como acierto
            positivos = {b: r for b, r in positivos.items() if r >= relevancia_minima}
            if not positivos:
                continue
        relevantes = set(positivos)
        ndcgs.append(ndcg_at_k(positivos, ranking, k))
        recalls.append(recall_at_k(relevantes, ranking, k))
        precisions.append(precision_at_k(relevantes, ranking, k))
        hits.append(hit_rate_at_k(relevantes, ranking, k))
        rrs.append(mrr(relevantes, ranking))
        aps.append(average_precision_at_k(relevantes, ranking, k))

        if train_libros is not None:
            top_k_set = set(ranking[:k])
            # detalle por (lector, item): habilita segmentar los aciertos por
            # cualquier atributo del item sin re-implementar la construccion de
            # candidatos, que es de donde salen los sesgos. Clave nueva: nada de
            # lo que evaluate() ya devolvia cambia. (2026-09-17)
            for item in positivos:
                hit = item in top_k_set
                aciertos_por_item.append((id_lector, item, hit))
                (hits_cold if item not in train_libros else hits_warm).append(hit)

    resultado[f"ndcg@{k}"] = float(np.mean(ndcgs))
    resultado[f"recall@{k}"] = float(np.mean(recalls))
    resultado[f"precision@{k}"] = float(np.mean(precisions))
    resultado[f"hitrate@{k}"] = float(np.mean(hits))
    resultado[f"map@{k}"] = float(np.mean(aps))
    resultado["mrr"] = float(np.mean(rrs))
    # detalle por usuario, para el test de Wilcoxon (plan, seccion 6.3)
    resultado["_aciertos_por_item"] = aciertos_por_item
    resultado["_ndcg_por_usuario"] = ndcgs
    resultado["_recall_por_usuario"] = recalls

    if train_libros is not None:
        if hits_cold:
            resultado[f"hitrate@{k}_cold"] = float(np.mean(hits_cold))
        if hits_warm:
            resultado[f"hitrate@{k}_warm"] = float(np.mean(hits_warm))

    return resultado
