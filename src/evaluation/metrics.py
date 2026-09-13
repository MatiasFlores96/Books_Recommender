"""Implementacion unica de las metricas de evaluacion (plan, seccion 8.2:
una sola implementacion para todos los modelos, evita bugs de leakage por
reimplementar evaluacion por modelo).

Rating prediction: RMSE, MAE.
Ranking: NDCG@k con relevancia graduada (el rating real 1-10 como score de
relevancia, no binario -- ver plan seccion 2), Recall@k.
"""

import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def dcg_at_k(relevancias: list[float], k: int) -> float:
    relevancias = relevancias[:k]
    return sum(rel / np.log2(i + 2) for i, rel in enumerate(relevancias))


def ndcg_at_k(relevancia_por_item: dict, ranking: list, k: int) -> float:
    """NDCG@k para un usuario. `relevancia_por_item` mapea id_libro -> rating
    real (relevancia graduada); `ranking` es la lista de id_libro ordenada
    por el modelo (candidatos = positivos del usuario + negativos sampleados)."""
    relevancias_ranking = [relevancia_por_item.get(item, 0.0) for item in ranking]
    dcg = dcg_at_k(relevancias_ranking, k)
    ideal = sorted(relevancia_por_item.values(), reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(relevantes: set, ranking: list, k: int) -> float:
    """Fraccion de los items relevantes del usuario que aparecen en el top-k."""
    if not relevantes:
        return 0.0
    top_k = set(ranking[:k])
    return len(top_k & relevantes) / len(relevantes)
