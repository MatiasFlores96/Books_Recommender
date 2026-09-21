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


def precision_at_k(relevantes: set, ranking: list, k: int) -> float:
    """Fraccion del top-k que es relevante. Complementaria de recall: en este
    dataset la mayoria de los usuarios tiene pocos positivos en test, asi que
    precision@10 esta acotada por arriba muy por debajo de 1 -- es comparable
    ENTRE modelos, no interpretable en valor absoluto."""
    if k <= 0:
        return 0.0
    return len(set(ranking[:k]) & relevantes) / k


def hit_rate_at_k(relevantes: set, ranking: list, k: int) -> float:
    """1 si al menos un item relevante entra al top-k, 0 si no."""
    return 1.0 if set(ranking[:k]) & relevantes else 0.0


def mrr(relevantes: set, ranking: list, k: int | None = None) -> float:
    """Reciproco del rango del PRIMER acierto (0 si no hay ninguno). Premia
    poner un acierto arriba de todo, que es lo que importa cuando el usuario
    solo mira las primeras posiciones."""
    for i, item in enumerate(ranking if k is None else ranking[:k]):
        if item in relevantes:
            return 1.0 / (i + 1)
    return 0.0


def average_precision_at_k(relevantes: set, ranking: list, k: int) -> float:
    """AP@k: precision promediada en cada posicion donde hay un acierto,
    normalizada por el minimo entre k y la cantidad de relevantes. Promediada
    sobre usuarios da MAP@k."""
    if not relevantes:
        return 0.0
    aciertos, suma = 0, 0.0
    for i, item in enumerate(ranking[:k]):
        if item in relevantes:
            aciertos += 1
            suma += aciertos / (i + 1)
    return suma / min(len(relevantes), k)


# ---------------------------------------------------------------------------
# Beyond-accuracy (2026-09-14). Todas toman `recomendaciones`: dict
# id_lector -> top-k, que es la salida del modelo sobre el CATALOGO COMPLETO.
# Con 100 negativos sampleados la cobertura queda acotada artificialmente y
# estas metricas pierden sentido -- ver resultados.md, entrada beyond-accuracy.
# ---------------------------------------------------------------------------


def cobertura_catalogo(recomendaciones: dict, n_catalogo: int) -> float:
    """Fraccion del catalogo que el modelo llega a recomendarle a ALGUIEN.
    Un modelo con cobertura 1% concentra todas sus listas en el mismo 1% de
    los items, por bueno que sea su NDCG."""
    if n_catalogo <= 0:
        return 0.0
    distintos = {libro for lista in recomendaciones.values() for libro in lista}
    return len(distintos) / n_catalogo


def gini(recomendaciones: dict, n_catalogo: int) -> float:
    """Concentracion de las recomendaciones sobre el catalogo: 0 = repartido
    parejo, 1 = todo a los mismos items. Se cuentan TAMBIEN los items nunca
    recomendados (cuentan 0); si no, el indice premiaria al modelo que ignora
    media biblioteca."""
    if n_catalogo <= 0:
        return 0.0
    conteo: dict = {}
    for lista in recomendaciones.values():
        for libro in lista:
            conteo[libro] = conteo.get(libro, 0) + 1
    x = np.zeros(n_catalogo, dtype=np.float64)
    vistos = np.array(list(conteo.values()), dtype=np.float64)
    x[: len(vistos)] = vistos
    x.sort()
    total = x.sum()
    if total <= 0:
        return 0.0
    n = len(x)
    indices = np.arange(1, n + 1)
    return float((2 * (indices * x).sum()) / (n * total) - (n + 1) / n)


def novedad(recomendaciones: dict, popularidad: dict, n_interacciones: int) -> float:
    """Auto-informacion media de lo recomendado: -log2(p(item)), con p(item)
    la frecuencia relativa en train. Mas alto = items menos populares. Un item
    nunca visto en train se trata con el piso de 1 interaccion (la maxima
    novedad medible), no con probabilidad 0."""
    if n_interacciones <= 0:
        return 0.0
    valores = []
    for lista in recomendaciones.values():
        for libro in lista:
            p = max(popularidad.get(libro, 0), 1) / n_interacciones
            valores.append(-np.log2(p))
    return float(np.mean(valores)) if valores else 0.0


def diversidad_intra_lista(recomendaciones: dict, embeddings: np.ndarray, libro_idx: dict) -> float:
    """1 - coseno medio entre todos los pares del top-k, promediado sobre
    usuarios. Alto = la lista ofrece cosas distintas entre si. Los items sin
    embedding se descartan (no se los cuenta como distintos)."""
    normas = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalizados = embeddings / np.maximum(normas, 1e-12)
    valores = []
    for lista in recomendaciones.values():
        idxs = [libro_idx[b] for b in lista if b in libro_idx]
        if len(idxs) < 2:
            continue
        v = normalizados[idxs]
        sim = v @ v.T
        n = len(idxs)
        suma = (sim.sum() - np.trace(sim)) / (n * (n - 1))  # triangular sup., sin diagonal
        valores.append(1.0 - float(suma))
    return float(np.mean(valores)) if valores else 0.0


def serendipia(recomendaciones: dict, recomendaciones_primitivo: dict,
               relevantes_por_usuario: dict, k: int) -> float:
    """Serendipia segun Ge, Delgado-Battenfeld & Jannach (RecSys 2010):
    fraccion del top-k que es RELEVANTE Y ADEMAS INESPERADA, entendiendo por
    inesperado "que un modelo primitivo no lo habria recomendado".

        SRDP@k = |{i en top-k : i relevante Y i no esta en el top-k primitivo}| / k

    El modelo primitivo es Popularidad: es lo que el usuario puede encontrar
    solo, sin sistema. Separar las dos condiciones es lo que hace util a la
    metrica -- un modelo puede ser muy inesperado recomendando cualquier cosa
    (novedad alta, serendipia cero) o muy acertado recomendando best-sellers
    (precision alta, serendipia cero). Solo cuentan los aciertos que el usuario
    no habria conseguido sin el sistema."""
    if k <= 0:
        return 0.0
    valores = []
    for lector, lista in recomendaciones.items():
        relevantes = relevantes_por_usuario.get(lector, set())
        esperados = set(recomendaciones_primitivo.get(lector, ())[:k])
        utiles = [b for b in lista[:k] if b in relevantes and b not in esperados]
        valores.append(len(utiles) / k)
    return float(np.mean(valores)) if valores else 0.0
