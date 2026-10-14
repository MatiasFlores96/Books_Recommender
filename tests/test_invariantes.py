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


def test_hibrido_con_perfil_usa_el_ranking_del_content_based():
    """Con cb_ranking="perfil", la mezcla lineal tiene que pedirle a
    content-based su puntaje de RANKING (similitud al perfil), no la nota
    predicha: si no, se mide contra un content-based distinto del de la
    configuracion final (2026-09-23)."""
    from types import SimpleNamespace

    from src.models.hybrid import HybridRecommender

    h = HybridRecommender(alpha=0.0, rank_mode="als", cb_ranking="perfil")
    assert h.cb.ranking == "perfil"
    h.cf.lector_idx = {"u1": 0}
    h.cf.libro_idx = {"b1": 0, "b2": 1}
    # CF preferiria b1; con alpha=0 manda content-based
    h.cf.als = SimpleNamespace(user_factors=np.array([[1.0]]), item_factors=np.array([[2.0], [1.0]]))
    h.cb.libro_idx = {"b1": 0, "b2": 1}
    pedidos = []

    def falso_scores(id_lector, candidatos, para_ranking=False):
        pedidos.append(para_ranking)
        return np.array([0.1, 0.9], dtype=np.float32)

    h.cb._scores = falso_scores
    assert h.rank_topk("u1", ["b1", "b2"], k=2) == ["b2", "b1"]
    assert pedidos == [True], "el hibrido no pidio el puntaje de ranking de content-based"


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


# ---------------------------------------------------------------------------
# Metricas agregadas 2026-09-14. Casos con respuesta conocida a mano: si alguna
# de estas se rompe, toda la tabla de metricas completas queda invalidada.
# ---------------------------------------------------------------------------


def test_gini_extremos():
    """Gini = 0 cuando todo esta repartido parejo; alto cuando se concentra."""
    from src.evaluation.metrics import gini

    parejo = {"u": ["a"], "v": ["b"], "w": ["c"]}
    concentrado = {"u": ["a"], "v": ["a"], "w": ["a"]}
    assert gini(parejo, 3) == pytest.approx(0.0, abs=1e-9)
    assert gini(concentrado, 3) > 0.6
    # los items nunca recomendados TIENEN que contar: si no, un modelo que
    # ignora medio catalogo pareceria mejor repartido de lo que es
    assert gini(parejo, 100) > gini(parejo, 3)


def test_novedad_es_autoinformacion():
    """-log2(p): un item con 1 de 100 interacciones da exactamente 6.6439."""
    from src.evaluation.metrics import novedad

    assert novedad({"u": ["x"]}, {"x": 1}, 100) == pytest.approx(6.643856, abs=1e-5)
    # mas popular -> menos novedoso
    assert novedad({"u": ["x"]}, {"x": 50}, 100) < novedad({"u": ["x"]}, {"x": 2}, 100)


def test_serendipia_exige_relevancia_Y_sorpresa():
    """Las dos condiciones son necesarias: un acierto que Popularidad ya daba
    NO cuenta, y una sorpresa que no es relevante tampoco."""
    from src.evaluation.metrics import serendipia

    rec = {"u": ["a", "b"]}
    # 'a' es relevante pero el primitivo ya lo recomendaba -> solo cuenta 'b'
    assert serendipia(rec, {"u": ["a"]}, {"u": {"a", "b"}}, 2) == pytest.approx(0.5)
    # ambos relevantes y ninguno esperado -> 1.0
    assert serendipia(rec, {"u": []}, {"u": {"a", "b"}}, 2) == pytest.approx(1.0)
    # inesperados pero no relevantes -> 0.0
    assert serendipia(rec, {"u": []}, {"u": set()}, 2) == pytest.approx(0.0)


def test_diversidad_intra_lista():
    """1 - coseno medio: ortogonales -> 1.0, identicos -> 0.0."""
    from src.evaluation.metrics import diversidad_intra_lista

    emb = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    idx = {"a": 0, "b": 1, "c": 2}
    assert diversidad_intra_lista({"u": ["a", "b"]}, emb, idx) == pytest.approx(1.0, abs=1e-6)
    assert diversidad_intra_lista({"u": ["a", "c"]}, emb, idx) == pytest.approx(0.0, abs=1e-6)


def test_mrr_y_map_posicionales():
    """MRR mira solo el primer acierto; MAP pondera todas las posiciones."""
    from src.evaluation.metrics import average_precision_at_k, mrr

    assert mrr({"b"}, ["a", "b", "c"]) == pytest.approx(0.5)
    assert mrr({"z"}, ["a", "b", "c"]) == pytest.approx(0.0)
    # aciertos en las posiciones 1 y 3: (1/1 + 2/3) / 2
    assert average_precision_at_k({"a", "c"}, ["a", "b", "c"], 3) == pytest.approx(0.833333, abs=1e-5)
    # el mismo par de aciertos mas arriba tiene que puntuar mejor
    mejor = average_precision_at_k({"a", "b"}, ["a", "b", "c"], 3)
    assert mejor > average_precision_at_k({"a", "c"}, ["a", "b", "c"], 3)


def test_evaluate_no_cambio_sus_claves_viejas():
    """Las metricas nuevas se agregaron como claves NUEVAS: nada de lo que
    evaluate() ya devolvia puede haber cambiado de nombre."""
    import inspect

    from src.evaluation import evaluator

    fuente = inspect.getsource(evaluator.evaluate)
    for clave in ['"rmse"', '"mae"', 'f"ndcg@{k}"', 'f"recall@{k}"',
                  'f"hitrate@{k}_cold"', 'f"hitrate@{k}_warm"',
                  '"_ndcg_por_usuario"', '"_recall_por_usuario"']:
        assert clave in fuente, f"desaparecio la clave {clave} de evaluate()"


# ---------------------------------------------------------------------------
# Tests agregados en la revision del 2026-09-21: cubren el codigo que cambio
# en la ultima semana y que hasta ahora solo habia pasado smoke tests. Mismo
# criterio que el resto del archivo: cada uno fija un invariante cuya
# violacion ya ocurrio, o que sostiene directamente una afirmacion de la tesis.
# ---------------------------------------------------------------------------


class _RankingFijo:
    """Submodelo de juguete: ordena los candidatos segun una lista fija."""

    def __init__(self, orden):
        self.orden = orden
        self.lector_idx = {"u1": 0}

    def fit(self, *a, **k):
        pass

    def predict_rating(self, u, i):
        return 7.0

    def rank_topk(self, u, candidatos, k):
        return sorted(candidatos, key=self.orden.index)[:k]


def _train_con_popularidad():
    """b_frio: 0 interacciones - b_tibio: 3 - b_caliente: 30."""
    filas = [("u%d" % i, "b_caliente", 8) for i in range(30)]
    filas += [("u%d" % i, "b_tibio", 7) for i in range(3)]
    return pd.DataFrame([{"id_lector": u, "id_libro": b, "rating": r,
                          "fecha": pd.Timestamp("2020-01-01")} for u, b, r in filas])


# --- El router: el aporte central de la tesis no tenia ni un test --------

def test_router_con_umbral_alto_es_el_two_tower_y_con_umbral_negativo_es_cf():
    """Los dos extremos del umbral tienen que reproducir EXACTAMENTE a cada
    componente. Es la propiedad que el barrido de umbral mostro empiricamente
    (la curva converge al Two-Tower con umbral alto) y la que sostiene que el
    router es un continuo entre sus dos modelos y no un tercer modelo."""
    from src.models.router import RouterRecommender

    cand = ["b_frio", "b_tibio", "b_caliente"]
    cf = _RankingFijo(["b_caliente", "b_tibio", "b_frio"])   # CF: calientes arriba
    tt = _RankingFijo(["b_frio", "b_tibio", "b_caliente"])   # TT: frios arriba
    train = _train_con_popularidad()

    todo_tt = RouterRecommender(umbral=10**9, cf=cf, tt=tt)
    todo_tt.fit(train)
    nada_tt = RouterRecommender(umbral=-1, cf=cf, tt=tt)
    nada_tt.fit(train)
    assert todo_tt.rank_topk("u1", cand, 3) == tt.rank_topk("u1", cand, 3)
    assert nada_tt.rank_topk("u1", cand, 3) == cf.rank_topk("u1", cand, 3)


def test_router_conmuta_por_la_popularidad_en_train():
    """Con umbral=5, b_frio (0 interacciones) y b_tibio (3) los puntua el
    Two-Tower y b_caliente (30) lo puntua CF. El caso esta armado para que el
    resultado DISCRIMINE: CF y el Two-Tower ubican a b_tibio en extremos
    opuestos, asi que el orden final solo sale bien si se uso el modelo
    correcto para cada libro.

    (Una primera version de este test no discriminaba: b_tibio quedaba ultimo
    tanto si el router usaba el Two-Tower como si usaba CF, porque los otros
    dos sacaban el percentil maximo. Fallaba sobre un router correcto.)

        percentiles CF :  b_caliente 1.0 | b_frio 0.5 | b_tibio 0.0
        percentiles TT :  b_tibio 1.0    | b_frio 0.5 | b_caliente 0.0
        router correcto:  b_frio 0.5 (TT) | b_tibio 1.0 (TT) | b_caliente 1.0 (CF)
                          -> b_frio queda ULTIMO
        si b_tibio usara CF:  b_tibio 0.0 -> b_tibio quedaria ultimo
    """
    from src.models.router import RouterRecommender

    cand = ["b_frio", "b_tibio", "b_caliente"]
    cf = _RankingFijo(["b_caliente", "b_frio", "b_tibio"])
    tt = _RankingFijo(["b_tibio", "b_frio", "b_caliente"])
    ro = RouterRecommender(umbral=5, cf=cf, tt=tt)
    ro.fit(_train_con_popularidad())
    top = ro.rank_topk("u1", cand, 3)
    assert top[-1] == "b_frio", (
        f"orden {top}: b_tibio (3 interacciones, umbral 5) no tomo el "
        "percentil del Two-Tower -- el router no esta conmutando por segmento"
    )


def test_router_construye_sus_componentes_desde_config_final(monkeypatch):
    """BUG del 2026-09-14: el router armaba su Two-Tower interno con
    parametros escritos a mano (epochs=5) mientras la config final ya estaba
    en epochs=10, asi que su fila de la tabla maestra no era comparable con la
    del Two-Tower. Ahora tiene que pedirle ambos componentes a config_final."""
    import src.config_final as cfg
    from src.models.router import RouterRecommender

    pedidos = []

    def falso(nombre, seed=42, **kw):
        pedidos.append(nombre)
        return _RankingFijo(["b_frio", "b_tibio", "b_caliente"])

    monkeypatch.setattr(cfg, "crear_modelo", falso)
    RouterRecommender().fit(_train_con_popularidad())
    assert pedidos == ["cf_classic", "two_tower"], pedidos


# --- Splits del protocolo comun --------------------------------------------

def test_los_splits_comunes_son_el_filtro_por_embedding():
    """BUG del 2026-09-16: `construir_splits_comunes` se referenciaba por
    nombre pero NO EXISTIA; los *_comun, sobre los que corre todo el capitulo,
    se habian generado con un comando suelto. El invariante que la funcion
    reconstruida tiene que cumplir: cada *_comun es exactamente su split base
    filtrado a los libros con embedding de resumen."""
    base = Path(__file__).resolve().parents[1] / "data" / "processed"
    if not (base / "train_comun.parquet").exists():
        pytest.skip("faltan los splits procesados")
    con_emb = set(pd.read_parquet(base / "embeddings_resumen_index.parquet")["id_libro"])
    for nombre in ("train", "test", "train_tune", "validation"):
        esperado = pd.read_parquet(base / f"{nombre}.parquet")
        esperado = esperado[esperado["id_libro"].isin(con_emb)]
        real = pd.read_parquet(base / f"{nombre}_comun.parquet")
        assert len(real) == len(esperado), f"{nombre}_comun no es el filtro por embedding"
        assert set(real["id_libro"]) <= con_emb, f"{nombre}_comun tiene libros sin embedding"


# --- Cache de criticas con ids desalineados ---------------------------------

def test_verificar_pares_falla_si_el_filtro_casi_no_matchea():
    """BUG del 2026-09-14: el indice del cache de criticas quedo con los
    id_lector PREVIOS a la seudonimizacion; filtrar por par (lector, libro)
    contra un split actual daba interseccion CERO y se escribian embeddings
    vacios sin ningun error. `_verificar_pares` tiene que fallar ruidosamente."""
    from src.models.content_based import _verificar_pares

    with pytest.raises(RuntimeError):
        _verificar_pares(np.array([True] + [False] * 99), "test")   # 1% matchea
    _verificar_pares(np.array([True] * 90 + [False] * 10), "test")  # 90%: no falla


# --- Torre de item con varios categoricos -----------------------------------

def test_categorico_desconocido_aporta_un_vector_nulo():
    """El indice 0 de cada categorico significa valor no visto en train y
    tiene que contribuir CERO, no un embedding aleatorio sin entrenar. Es lo
    que permite que un libro frio de autor desconocido no reciba ruido -- y
    tiene que valer para cada columna por separado, no solo para la primera
    (el refactor a `cat_sizes` paso de un categorico a varios)."""
    import keras

    from src.models.two_tower import ContentItemTower

    keras.utils.set_random_seed(0)
    torre = ContentItemTower(num_items=5, content_dim=4, emb_dim=16, cat_sizes=(10, 7))
    cat = np.array([[0, 0], [4, 5]], dtype=np.int32)   # fila 0: ambos desconocidos
    vec = keras.ops.convert_to_numpy(torre._cat_vec(cat))
    assert vec.shape == (2, 2 * torre.cat_dim), "cada categorico aporta cat_dim columnas"
    assert np.allclose(vec[0], 0.0), "un categorico desconocido aporto un vector no nulo"
    assert not np.allclose(vec[1], 0.0), "un categorico conocido aporto un vector nulo"
    # el desconocido tiene que anularse columna por columna, no en bloque
    mixto = keras.ops.convert_to_numpy(torre._cat_vec(np.array([[4, 0]], dtype=np.int32)))
    assert not np.allclose(mixto[0, : torre.cat_dim], 0.0)
    assert np.allclose(mixto[0, torre.cat_dim :], 0.0), "la segunda columna no se anulo"


# --- Decision de diseno que explica la tabla de validacion ------------------

def test_lector_desconocido_recibe_el_orden_de_entrada():
    """NO es un bug: documenta una decision de diseno con consecuencias medidas.
    Ningun modelo personalizado tiene fallback para un lector que no vio en
    train -- devuelven los candidatos en el orden de entrada, que el evaluador
    baraja, o sea un ranking al azar. Por eso CF, Two-Tower y router dan el MISMO
    NDCG exacto en lectores sin historial (0.1602 en test), y por eso
    Popularidad gana la tabla de validacion (36,5% de lectores frios).

    Si se agrega un fallback por popularidad, este test tiene que cambiar -- y
    con el, todas las tablas y la discusion del cold-start de lector."""
    from src.models.cf_classic import CFClassicRecommender

    cf = CFClassicRecommender(als_factors=2, als_iterations=2)
    cf.fit(_train_juguete())
    cand = ["b3", "b1", "b2"]
    assert cf.rank_topk("lector_nunca_visto", cand, 3) == cand


# ---------------------------------------------------------------------------
# Revision de integridad del 2026-09-21: dos guardas contra ids de lector
# desalineados entre tablas. Mismo modo de falla que `_verificar_pares`
# (resultado degenerado sin ningun error), en los dos lugares donde todavia
# podia pasar en silencio.
# ---------------------------------------------------------------------------


def _parquet_lectores(carpeta, nombre, ids):
    pd.DataFrame({"id_lector": ids, "id_libro": ["b1"] * len(ids)}).to_parquet(
        carpeta / f"{nombre}.parquet", index=False)


def test_anonimizar_falla_ante_un_estado_mixto(tmp_path, monkeypatch):
    """Re-correr `preprocessing` despues de seudonimizar reescribe las tablas
    base con los nombres de usuario reales y deja los splits en L<n>. Antes,
    anonimizar armaba un mapa nuevo sobre la union: la misma persona recibia
    dos seudonimos distintos y el mapa original se sobreescribia."""
    import src.data.anonimizar as an

    monkeypatch.setattr(an, "PROCESSED_DIR", tmp_path)
    _parquet_lectores(tmp_path, "lectores", ["usuario_ficticio_1", "usuario_ficticio_2"])   # crudos
    _parquet_lectores(tmp_path, "train", ["L7", "L3"])                     # seudonimizados
    with pytest.raises(RuntimeError, match="mixto"):
        an.main()
    assert not (tmp_path / "_mapa_lectores_NO_PUBLICAR.parquet").exists(), \
        "escribio un mapa nuevo antes de fallar"


def test_anonimizar_no_toca_datos_ya_seudonimizados(tmp_path, monkeypatch):
    import src.data.anonimizar as an

    monkeypatch.setattr(an, "PROCESSED_DIR", tmp_path)
    _parquet_lectores(tmp_path, "lectores", ["L1", "L2"])
    _parquet_lectores(tmp_path, "train", ["L2", "L1"])
    an.main()
    assert pd.read_parquet(tmp_path / "train.parquet")["id_lector"].tolist() == ["L2", "L1"]


def test_perfil_de_criticas_falla_si_los_lectores_no_matchean(tmp_path, monkeypatch):
    """`load_user_criticas_profile` le da vector cero al lector sin perfil. Si
    el cache se construyo antes de seudonimizar, NINGUN lector matchea: la
    torre de usuario entrena con ceros y el resultado se parece a un empate
    con la base, que es justo lo que se reporto para esa variante. Tiene que
    fallar ruidosamente."""
    import src.models.two_tower as tt

    monkeypatch.setattr(tt, "PROCESSED_DIR", tmp_path)
    np.save(tmp_path / "perfil_lector_criticas.npy", np.ones((2, 4), dtype=np.float32))
    pd.DataFrame({"id_lector": ["L1", "L2"]}).to_parquet(
        tmp_path / "perfil_lector_criticas_index.parquet", index=False)

    perfiles = tt.load_user_criticas_profile({"L2": 0, "L1": 1, "L9": 2})   # 2 de 3: pasa
    assert perfiles[:2].all() and not perfiles[2].any()
    with pytest.raises(RuntimeError):
        tt.load_user_criticas_profile({"usuario_ficticio_1": 0, "usuario_ficticio_2": 1})    # 0 de 2


# ---------------------------------------------------------------------------
# Revision de la implementacion de los modelos (2026-09-21): dos
# hiperparametros del Two-Tower que se "tunearon" sin que tuvieran efecto.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("list_wise", [False, True])
def test_l2_del_two_tower_entra_en_la_perdida(list_wise):
    """BUG del 2026-09-21: `TwoTower.compute_loss` sobrescribe el de Keras y
    no sumaba los terminos de regularizacion, asi que `l2` no hacia nada
    (pesos identicos bit a bit con l2=0 y l2=10). El l2=0.001 "tuneado" de la
    variante de regresion y el eje l2 del experimento 06 no probaron nada."""
    import keras

    from src.models.two_tower import TwoTower

    keras.utils.set_random_seed(0)
    m = TwoTower(5, 6, 4, emb_dim=8, l2=1.0, list_wise=list_wise)
    forma = (8, 3) if list_wise else (8, 1)
    x = [np.zeros((8, 1), dtype="int32"), np.ones(forma, dtype="int32"),
         np.ones((*forma[:1], 3, 4) if list_wise else (8, 4), dtype="float32")]
    y = (np.tile([[1.0, 0.0, 0.0]], (8, 1)) if list_wise else np.full((8,), 7.0)).astype("float32")
    y_pred = m(x)
    total = float(keras.ops.convert_to_numpy(m.compute_loss(x, y, y_pred, None)))
    sin_reg = float(keras.ops.convert_to_numpy(m.loss_fn(y, y_pred)))
    assert m.losses, "no se registro ningun termino de regularizacion"
    assert total > sin_reg + 1e-6, "el l2 no entra en la perdida"


def test_learning_rate_del_two_tower_se_aplica():
    """BUG del 2026-09-21: sin `lr_schedule`, el optimizador era el string
    "adam" y `learning_rate` se ignoraba. El barrido de learning_rate del
    experimento 06 entreno tres veces con la tasa por defecto."""
    import keras

    from src.models.two_tower import TwoTowerRecommender

    opt = TwoTowerRecommender(learning_rate=0.0123)._build_optimizer(1000)
    assert float(keras.ops.convert_to_numpy(opt.learning_rate)) == pytest.approx(0.0123)


def test_una_variante_no_se_filtra_a_la_config_final(monkeypatch):
    """Una corrida de variante no puede contaminar la config final ni pisar los
    CSV de resultados/. Sin CONFIG_VARIANTE: config final y resultados/. Con
    ella: sus overrides, SOLO en los modelos que nombra, y resultados/<nombre>/.
    Un nombre inexistente tiene que fallar, no caer en silencio a la final."""
    import src.config_final as cfg

    monkeypatch.setitem(cfg.VARIANTES, "_prueba", {"two_tower": {"emb_dim": 7}})
    final_tt = cfg.CONFIG_FINAL["two_tower"]["emb_dim"]
    final_cb = cfg.CONFIG_FINAL["content_based"]["ranking"]

    monkeypatch.delenv("CONFIG_VARIANTE", raising=False)
    assert cfg.crear_modelo("two_tower").emb_dim == final_tt
    assert cfg.dir_resultados() == cfg.RESULTADOS_DIR

    monkeypatch.setenv("CONFIG_VARIANTE", "_prueba")
    assert cfg.crear_modelo("two_tower").emb_dim == 7
    assert cfg.crear_modelo("content_based").ranking == final_cb, "la variante toco otro modelo"
    destino = cfg.dir_resultados()
    assert destino == cfg.RESULTADOS_DIR / "_prueba"
    destino.rmdir()   # dir_resultados la crea; es de este test

    monkeypatch.setenv("CONFIG_VARIANTE", "no_existe")
    with pytest.raises(ValueError):
        cfg.crear_modelo("two_tower")


def test_la_variante_previa_reproduce_la_tabla_v7(monkeypatch):
    """`previa` tiene que devolver exactamente la config con la que se corrio la
    tabla v7 (archivada en resultados/historico/v7/): si no, esos numeros dejan
    de ser reproducibles."""
    import src.config_final as cfg

    monkeypatch.setenv("CONFIG_VARIANTE", "previa")
    assert cfg.crear_modelo("two_tower").l2 == 0.0
    assert cfg.crear_modelo("content_based").ranking == "rating"


# ---------------------------------------------------------------------------
# Modelos sumados el 2026-09-21 (pedido del director). Cada uno se verifica
# contra su definicion de referencia calculada de otra forma.
# ---------------------------------------------------------------------------


def _train_aleatorio(seed=0, n_u=30, n_i=20, p=0.3):
    rng = np.random.default_rng(seed)
    filas = [(f"u{u}", f"b{b}", int(rng.integers(1, 11)))
             for u in range(n_u) for b in range(n_i) if rng.random() < p]
    return pd.DataFrame(filas, columns=["id_lector", "id_libro", "rating"]).assign(
        fecha=pd.Timestamp("2020-01-01"))


@pytest.mark.parametrize("valores", ["binario", "rating"])
def test_ease_coincide_con_la_formula_cerrada(valores):
    """EASE invierte en el lugar con LAPACK y nunca materializa B. Tiene que dar
    exactamente x_u B con B = I - P diag(1/diag(P)), P = (X^T X + lambda I)^-1
    y diag(B) = 0, calculado directo con numpy."""
    from src.models.ease import EASERecommender

    train = _train_aleatorio()
    m = EASERecommender(lambda_=5.0, valores=valores)
    m.fit(train)
    X = np.zeros((len(m.lector_idx), len(m.libro_idx)))
    for r in train.itertuples():
        X[m.lector_idx[r.id_lector], m.libro_idx[r.id_libro]] = (
            1.0 if valores == "binario" else r.rating)
    P = np.linalg.inv(X.T @ X + 5.0 * np.eye(X.shape[1]))
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    libros = list(m.libro_idx)
    for u in list(m.lector_idx)[:10]:
        esperado = (X[m.lector_idx[u]] @ B)[[m.libro_idx[b] for b in libros]]
        assert np.allclose(m._scores(u, libros), esperado, atol=1e-4)


def test_user_knn_coincide_con_la_suma_a_mano():
    from src.models.user_knn import UserKNNRecommender

    m = UserKNNRecommender(k=5, shrink=3.0)
    m.fit(_train_aleatorio())
    X = m.X.toarray()
    nrm = np.linalg.norm(X, axis=1)
    S = (X @ X.T) / (nrm[:, None] * nrm[None, :] + 3.0)
    np.fill_diagonal(S, 0.0)
    for fila in S:                       # conservar los 5 vecinos mas parecidos
        fila[np.argsort(-fila)[5:]] = 0.0
    for u in list(m.lector_idx)[:10]:
        assert np.allclose(m._scores_usuario(u), S[m.lector_idx[u]] @ X, atol=1e-4)


@pytest.mark.parametrize("algoritmo,params", [("pmf", {"n_factors": 4}),
                                              ("nmf", {"n_factors": 4, "biased": True}),
                                              ("baseline", {}),
                                              ("svdpp", {"n_factors": 4, "n_epochs": 3}),
                                              ("svd", {"n_factors": 4})])
def test_surprise_rankea_con_su_propia_estimacion(algoritmo, params):
    """El ranking de los modelos de surprise se calcula vectorizado con los
    parametros aprendidos (predict() libro por libro es inviable en catalogo
    completo). Tiene que coincidir con la estimacion de la propia libreria."""
    from src.models.surprise_models import SurpriseRecommender

    m = SurpriseRecommender(algoritmo, **params)
    m.fit(_train_aleatorio())
    u, libros = m.lector_idx["u3"], list(m.libro_idx)
    vec = m._estimar(u, np.array([m.libro_idx[b] for b in libros]))
    ref = np.array([m.algo.estimate(u, m.libro_idx[b]) for b in libros], dtype=float)
    assert np.allclose(vec, ref)


def test_svd_separado_es_el_mismo_svd_de_cf():
    """La tesis separa CF en SVD (nota) y ALS (ranking) (2026-09-24). La fila
    SVD solo es "el mismo modelo" si predice exactamente lo mismo que el SVD
    interno de CF con la configuracion final: si no, su RMSE no se podria
    presentar como el de CF."""
    from src.config_final import crear_modelo

    train = _train_aleatorio()
    svd = crear_modelo("svd", seed=7)
    cf = crear_modelo("cf_classic", seed=7)
    svd.fit(train)
    cf.fit(train)
    pares = [(u, b) for u in ["u1", "u3", "u5", "desconocido"] for b in list(svd.libro_idx)[:5] + ["nuevo"]]
    for u, b in pares:
        assert svd.predict_rating(u, b) == pytest.approx(cf.predict_rating(u, b)), (u, b)


@pytest.mark.parametrize("clave", ["user_knn", "ease", "bpr_mf", "pmf", "nmf"])
def test_modelos_nuevos_lector_desconocido_y_libro_desconocido(clave):
    """Misma decision de diseno que el resto de los personalizados: lector
    nunca visto -> orden de entrada; libro nunca visto -> al fondo."""
    from src.config_final import CONFIG_FINAL
    from src.config_final import crear_modelo

    ajustes = {"user_knn": {"k": 5}, "ease": {"lambda_": 5.0}, "bpr_mf": {"factors": 4, "iterations": 5},
               "pmf": {"n_factors": 4}, "nmf": {"n_factors": 4}}[clave]
    m = crear_modelo(clave, **ajustes)
    m.fit(_train_aleatorio())
    cand = ["b1", "b2", "libro_nuevo", "b3"]
    assert m.rank_topk("lector_nunca_visto", cand, 4) == cand
    assert m.rank_topk("u3", cand, 4)[-1] == "libro_nuevo"
    assert CONFIG_FINAL[clave] is not None


def test_fusion_de_parciales_reemplaza_agrega_y_ordena(tmp_path, monkeypatch):
    """22_fusionar_parciales: una fila existente se reemplaza, una nueva se
    agrega, el resto queda intacto y la tabla termina en orden de familia."""
    import importlib.util

    ruta = Path(__file__).resolve().parents[1] / "experimentos" / "22_fusionar_parciales.py"
    spec = importlib.util.spec_from_file_location("fusion", ruta)
    fusion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fusion)

    pd.DataFrame({"clave": ["cf_classic", "two_tower"], "ndcg": [0.5, 0.6]}).to_csv(
        tmp_path / "t.csv", index=False)
    pd.DataFrame({"clave": ["two_tower", "ease"], "ndcg": [0.7, 0.55]}).to_csv(
        tmp_path / "t_parcial.csv", index=False)
    fusion.fusionar(tmp_path / "t_parcial.csv")
    d = pd.read_csv(tmp_path / "t.csv")
    assert d["clave"].tolist() == ["cf_classic", "ease", "two_tower"], "orden de familia"
    assert d.set_index("clave").loc["two_tower", "ndcg"] == 0.7, "no reemplazo"
    assert d.set_index("clave").loc["cf_classic", "ndcg"] == 0.5, "toco una fila ajena"
    assert not (tmp_path / "t_parcial.csv").exists()


def test_aleatorio_no_depende_del_orden_de_entrada():
    """BUG del 2026-09-22: el Aleatorio devolvia el orden de entrada, que en el
    protocolo de catalogo completo es el orden del universo (del scraping,
    correlacionado con la popularidad): recall 10 veces mayor que el azar. Tiene
    que barajar por su cuenta, de forma reproducible."""
    from src.models.aleatorio import AleatorioRecommender

    m = AleatorioRecommender(seed=1)
    cand = [f"b{i}" for i in range(200)]
    a = m.rank_topk("u1", cand, 10)
    assert a != cand[:10], "devolvio el orden de entrada"
    assert a == m.rank_topk("u1", cand, 10), "no es reproducible"
    assert a != m.rank_topk("u2", cand, 10), "todos los lectores reciben la misma lista"
