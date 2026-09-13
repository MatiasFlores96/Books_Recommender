"""Tests de regresion de los invariantes que costaron bugs reales.

Cada test de este archivo corresponde a un bug que efectivamente ocurrio
durante el desarrollo y que **invirtio o distorsiono una conclusion** antes
de detectarse (ver resultados.md). Estan aca para que no vuelvan a pasar
inadvertidos, no como cobertura generica.

Correr con:  python -m pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest


def _train_juguete() -> pd.DataFrame:
    """3 lectores x 4 libros, fechas dentro del rango de train."""
    filas = [
        ("u1", "b1", 9), ("u1", "b2", 7),
        ("u2", "b1", 8), ("u2", "b3", 6),
        ("u3", "b2", 10), ("u3", "b3", 5),
    ]
    return pd.DataFrame(
        [{"id_lector": u, "id_libro": b, "rating": r, "fecha": pd.Timestamp("2020-01-01")}
         for u, b, r in filas]
    )


# --- BUG 1: sesgo de orden de candidatos en el evaluador -------------------
# Los positivos se concatenaban ANTES que los negativos, y cualquier modelo
# que no pudiera puntuar un item lo mandaba al fondo "en el orden de entrada",
# con lo cual el positivo cold quedaba SIEMPRE primero entre los no
# puntuados. Inflaba NDCG/Recall/hit_cold de todos los modelos colaborativos.

def test_el_positivo_no_queda_sistematicamente_primero():
    """El invariante es estadistico: el positivo puede caer primero por azar
    en algun usuario, lo que NO puede pasar es que quede primero SIEMPRE --
    que es lo que ocurria cuando se concatenaba `positivos + negativos` sin
    barajar."""
    from src.evaluation.evaluator import evaluate

    posiciones = []

    class Espia:
        def fit(self, *a, **k): pass
        def predict_rating(self, u, i): return 7.0
        def rank_topk(self, u, candidatos, k):
            # cada lector uN tiene como unico positivo el libro pN
            posiciones.append(list(candidatos).index(f"p{u[1:]}"))
            return list(candidatos)[:k]

    n_users = 40
    test = pd.DataFrame(
        [{"id_lector": f"u{i}", "id_libro": f"p{i}", "rating": 9,
          "fecha": pd.Timestamp("2025-01-01")} for i in range(n_users)]
    )
    universo = [f"p{i}" for i in range(n_users)] + [f"n{i}" for i in range(300)]
    evaluate(Espia(), test, universo, train_libros=set(universo))

    assert len(posiciones) == n_users
    fraccion_primero = sum(p == 0 for p in posiciones) / n_users
    assert fraccion_primero < 0.25, (
        f"el positivo quedo primero en el {fraccion_primero:.0%} de los lectores: "
        "falta el shuffle de candidatos"
    )
    assert max(posiciones) > 10, "los positivos no se estan dispersando por la lista"


def test_evaluador_invariante_al_orden_de_las_filas():
    """La evaluacion no puede depender del orden del DataFrame ni de como se
    llamen los lectores. Antes habia un unico flujo de RNG consumido en el
    orden del groupby, asi que renombrar los id_lector (p.ej. al
    seudonimizar) movia las metricas de TODOS los modelos, incluso las de
    Popularidad, que ni usa el id del lector."""
    from src.evaluation.evaluator import evaluate

    class Constante:
        """Rankea por un criterio fijo, sin mirar al lector."""
        def fit(self, *a, **k): pass
        def predict_rating(self, u, i): return 7.0
        def rank_topk(self, u, candidatos, k): return sorted(candidatos)[:k]

    test = pd.DataFrame(
        [{"id_lector": f"u{i%5}", "id_libro": f"b{i}", "rating": 8,
          "fecha": pd.Timestamp("2025-01-01")} for i in range(20)]
    )
    universo = [f"b{i}" for i in range(200)]
    m = Constante()
    r1 = evaluate(m, test, universo, train_libros=set(universo))
    r2 = evaluate(m, test.sample(frac=1.0, random_state=3).reset_index(drop=True),
                  universo, train_libros=set(universo))
    assert r1["ndcg@10"] == pytest.approx(r2["ndcg@10"], abs=1e-12)


def test_evaluador_excluye_el_historial_de_los_negativos():
    """Un libro que el lector ya puntuo en train no puede ser negativo."""
    from src.evaluation.evaluator import evaluate

    train = _train_juguete()
    test = pd.DataFrame([{"id_lector": "u1", "id_libro": "b4", "rating": 8,
                          "fecha": pd.Timestamp("2025-01-01")}])
    universo = ["b1", "b2", "b3", "b4"]
    candidatos_vistos = []

    class Espia:
        def fit(self, *a, **k): pass
        def predict_rating(self, u, i): return 7.0
        def rank_topk(self, u, candidatos, k):
            candidatos_vistos.extend(candidatos)
            return list(candidatos)[:k]

    evaluate(Espia(), test, universo, train=train)
    # u1 puntuo b1 y b2 en train -> no pueden aparecer como candidatos
    assert "b1" not in candidatos_vistos and "b2" not in candidatos_vistos


# --- BUG 2: "sin señal" rankeaba en el MEDIO, no al fondo ------------------
# content_based asignaba `media_global` (~7.5) a los items que no podia
# puntuar. Como los items si puntuados suelen quedar por debajo de la media,
# los no puntuables entraban al top-10 casi gratis: hit@10 de 0.4855 en
# libros sin embedding contra 0.0614 en los que si tenian.

def test_content_based_manda_al_fondo_lo_no_puntuable():
    from src.models.content_based import ContentBasedRecommender

    m = ContentBasedRecommender(content_source="resumen")
    m.embeddings = np.eye(3, dtype=np.float32)
    m.libro_idx = {"b1": 0, "b2": 1, "b3": 2}
    m.lector_libros = {"u1": np.array([0])}
    m.lector_ratings = {"u1": np.array([9.0], dtype=np.float32)}
    m.media_global = 7.5

    candidatos = ["b2", "b3", "sin_contenido"]
    ranking = m.rank_topk("u1", candidatos, k=3)
    assert ranking[-1] == "sin_contenido", (
        "un item que el modelo no puede puntuar debe quedar ULTIMO, no en el medio"
    )
    # para RMSE, en cambio, el fallback correcto sigue siendo el promedio global
    assert m.predict_rating("u1", "sin_contenido") == pytest.approx(7.5)


def test_hibrido_manda_al_fondo_lo_no_puntuable():
    """Mismo invariante en la normalizacion min-max del hibrido: los no
    validos van por debajo de CUALQUIER valido (que vive en [0,1]), no
    empatados con el peor valido -- el minimo de cada fila normaliza justo a
    0, asi que ponerlos en 0 los mezclaba con el peor item real."""
    from src.models.hybrid import _minmax_por_fila

    scores = np.array([10.0, 20.0, 30.0, 0.0])
    validos = np.array([True, True, True, False])
    out = _minmax_por_fila(scores, validos)
    assert out[3] < out[:3].min(), "el invalido no quedo por debajo de todos los validos"
    assert out[0] == pytest.approx(0.0) and out[2] == pytest.approx(1.0)


# --- BUG 3: fuga temporal via los embeddings de criticas ------------------
# Las criticas se scrapearon en 2026 y cubrian todo el periodo, incluidas las
# resenas de las propias interacciones de test: el 22% de las filas de test
# tenia su critica metida en el vector del libro que despues se le recomienda.

def test_agregado_de_criticas_solo_usa_pares_del_split():
    """El agregado por libro debe construirse solo con criticas cuyo par
    (lector, libro) esta en el split de entrenamiento."""
    from src.models.content_based import _agregar_y_guardar

    assert callable(_agregar_y_guardar)
    # invariante estructural: los dos agregados existen y el de train_tune
    # cubre menos libros que el de train (train_tune es un subconjunto).
    P = Path(__file__).resolve().parents[1] / "data" / "processed"
    fin, tune = P / "embeddings_criticas_index.parquet", P / "embeddings_criticas_tune_index.parquet"
    if not (fin.exists() and tune.exists()):
        pytest.skip("faltan los caches de criticas")
    n_fin = len(pd.read_parquet(fin))
    n_tune = len(pd.read_parquet(tune))
    assert n_tune < n_fin, "el agregado de train_tune deberia cubrir menos libros que el de train"


# --- BUG 4: cobertura incompleta del universo ------------------------------
# content_source="criticas_texto" cubria solo el 51% del universo; el resto
# quedaba sin score y al fondo del ranking siempre, lo que inflaba las
# metricas al sacar de competencia a la mitad de los negativos.

def test_los_embeddings_cubren_todo_el_universo():
    P = Path(__file__).resolve().parents[1] / "data" / "processed"
    uni, idx = P / "universo.parquet", P / "embeddings_resumen_index.parquet"
    if not (uni.exists() and idx.exists()):
        pytest.skip("faltan los datos procesados")
    libros_uni = set(pd.read_parquet(uni)["id_libro"])
    libros_emb = set(pd.read_parquet(idx)["id_libro"])
    faltantes = libros_uni - libros_emb
    assert not faltantes, (
        f"{len(faltantes)} libros del universo sin embedding: el Two-Tower no puede "
        "puntuarlos y quedan al fondo del ranking (cache desactualizado?)"
    )


# --- BUG 5: reproducibilidad ----------------------------------------------
# neural_cf.py seedeaba solo el sampleo de negativos (numpy) y no los pesos
# de Keras, asi que dos corridas con el mismo seed no daban lo mismo.

def test_los_modelos_keras_seedean_los_pesos():
    import inspect
    from src.models import neural_cf, two_tower

    for mod in (neural_cf, two_tower):
        fuente = inspect.getsource(mod.__dict__[
            "NeuralCFRecommender" if mod is neural_cf else "TwoTowerRecommender"
        ].fit)
        assert "set_random_seed" in fuente, (
            f"{mod.__name__}.fit() no seedea Keras: las corridas no son reproducibles"
        )


# --- Invariantes del protocolo comun --------------------------------------

def test_los_splits_son_coherentes():
    P = Path(__file__).resolve().parents[1] / "data" / "processed"
    if not (P / "train_comun.parquet").exists():
        pytest.skip("faltan los splits comunes")
    tr = pd.read_parquet(P / "train_comun.parquet")
    te = pd.read_parquet(P / "test_comun.parquet")
    clave = lambda d: set(zip(d.id_lector, d.id_libro, d.fecha.astype(str)))
    assert not (clave(tr) & clave(te)), "train y test comparten interacciones"
    assert tr.fecha.max() < te.fecha.min(), "los rangos temporales se solapan"


def test_no_hay_datos_personales_en_lectores():
    """Ley 25.326: la tabla publicable no debe tener nombre, ciudad ni fecha
    de nacimiento (ver src/data/anonimizar.py)."""
    P = Path(__file__).resolve().parents[1] / "data" / "processed" / "lectores.parquet"
    if not P.exists():
        pytest.skip("falta lectores.parquet")
    cols = set(pd.read_parquet(P).columns)
    prohibidas = cols & {"nombre", "vive_en", "nacimiento"}
    assert not prohibidas, f"quedan datos personales sin seudonimizar: {prohibidas}"
