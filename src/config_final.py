"""Fuente unica de verdad de la configuracion final de la tesis.

Antes de este modulo la config final vivia duplicada en cuatro lugares (el
yaml, el script de multi-seed, los defaults de router.py y scripts sueltos),
que es exactamente como se desincronizan los experimentos. Todo script de
`experimentos/` y `experiment.py` construyen los modelos desde aca.

PROTOCOLO COMUN (2026-09-09, decision con Matt): todos los modelos entrenan
y se evaluan sobre el subconjunto de libros que TODOS pueden representar --
los que tienen `resumen` --, de modo que ninguno acceda a datos que otro no
tenga. Ver resultados.md, "PROTOCOLO COMUN". Los archivos `*_comun.parquet`
los genera `src/data/splitting.py` + el filtro de `construir_splits_comunes()`.
"""

import os
from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
RESULTADOS_DIR = Path(__file__).resolve().parent.parent / "resultados"

# Config final de cada modelo, elegida SIEMPRE en train_tune/validation,
# nunca mirando test. La referencia de cada eleccion esta en resultados.md.
CONFIG_FINAL = {
    # m=2000, no el 20 original: re-tuneo 2026-09-13 bajo protocolo comun.
    # La curva llega a un plateau en 2000-10000 (NDCG 0.4392-0.4393, la
    # diferencia entre ellos es ruido); se toma el menor por parsimonia.
    # El 20 era un default nunca tuneado: la baseline estaba subtuneada.
    # Modelos sumados el 2026-09-21 a pedido del director. Los valores de
    # partida son los habituales de la literatura; los finales salen del
    # barrido en validacion (03_tuning.py), igual que el resto.
    "aleatorio": {},
    "user_knn": {"k": 300, "shrink": 1000},
    "baseline_only": {"algoritmo": "baseline"},
    "pmf": {"algoritmo": "pmf", "n_factors": 20, "n_epochs": 100, "reg_all": 0.3},
    # NMF SIN sesgos: la variante con sesgos se habia elegido con una sola
    # semilla (RMSE 1,816) pero con 3 es inestable -- una diverge (2,258). Sin
    # sesgos: 1,8815 +/- 0,0003, mejor en promedio y el NMF canonico.
    "nmf": {"algoritmo": "nmf", "n_factors": 30, "n_epochs": 100, "reg_pu": 0.4, "reg_qi": 0.4,
            "biased": False},
    "svdpp": {"algoritmo": "svdpp", "n_factors": 20, "n_epochs": 20, "reg_all": 0.1},
    # SVD con sesgos como modelo propio (2026-09-24): la tesis separa CF en sus
    # dos partes. Mismos hiperparametros que el SVD de cf_classic (los defaults
    # tuneados de esa clase), asi que su RMSE es identico al de CF; lo nuevo es
    # su ranking por nota predicha.
    "svd": {"algoritmo": "svd", "n_factors": 20, "reg_all": 0.1, "n_epochs": 20, "lr_all": 0.005},
    "bpr_mf": {"factors": 64, "learning_rate": 0.005, "regularization": 0.01, "iterations": 100},
    "ease": {"lambda_": 2500.0, "valores": "binario"},
    "popularity": {"m": 2000},
    "item_knn": {"k": 2000, "shrink": 1000},
    # CF es el unico modelo cuyos hiperparametros tuneados viven como DEFAULTS
    # DE LA CLASE (cf_classic.py: svd_factors=20, svd_reg_all=0.1, als_factors=10,
    # als_iterations=15, als_regularization=0.05) en vez de aca. Se deja asi a
    # proposito para no duplicarlos en dos lugares, que es como se desincronizan.
    # 2026-09-14: habia una clave "cf_classic_rmse_params" que parecia
    # autoritativa y no la leia nadie -- eliminada.
    "cf_classic": {},
    # alias: misma clase, se tunea contra RMSE en vez de NDCG (ver 03_tuning)
    "cf_classic_rmse": {},
    # ranking="perfil" ADOPTADO 2026-09-21 (tabla v8): rankea por similitud al
    # perfil del lector en vez de por rating predicho. Validacion +0,0493, 3/3
    # (experimento 20); test 0,1391 -> 0,2017. Ver resultados.md.
    # pesos_atributos ADOPTADO 2026-11-06 (decision de Matt, experimento 36):
    # autor, editorial y genero en el vector del libro, la misma informacion de
    # contenido que la torre del libro del Two-Tower. Pesos elegidos en
    # validacion con un barrido por coordenadas (0 a 10.000): +0,165 de NDCG@10,
    # 3/3 semillas. La v8 (solo resumen) queda en resultados/historico/v8_cb_resumen/.
    "content_based": {"content_source": "resumen", "ranking": "perfil",
                      "pesos_atributos": {"autor": 100.0, "editorial": 1.0, "genero": 1.0}},
    "neural_cf_ranking": {"objetivo": "ranking", "l2": 0.0, "epochs": 5},
    "neural_cf_regression": {"objetivo": "regression", "l2": 0.01, "epochs": 20},
    "two_tower": {
        "content_source": "resumen",
        # l2=1e-5 ADOPTADO 2026-09-21 (tabla v8). Hasta ese dia el l2 del
        # Two-Tower no tenia efecto (bug de compute_loss); re-medido en el
        # experimento 20: +0,0049 NDCG@10 en validacion, 3/3, a cambio de
        # -7,7% relativo de hit frio. Test: 0,6080 -> 0,6149.
        "l2": 1e-5,
        "use_genero": True,
        "use_autor": True,
        # use_editorial adoptado 2026-09-14: +0.0040 NDCG y +0.0072 Recall en
        # validacion, 3/3 seeds en ambas metricas (mismo estandar con el que se
        # adopto epochs=10). Aporte chico y explicado: NMI(autor, editorial)=0.652
        # -- un autor publica casi siempre con la misma editorial, asi que donde
        # ambos se conocen es informacion repetida. Su valor esta en el segmento
        # que el autor no cubre (96,4% de las filas frias tienen editorial vista
        # en train, contra 65,7% del autor). Ver resultados.md, "Features nuevas".
        "use_editorial": True,
        "n_negativos": 8,
        "cs_drop": 0.3,
        "emb_dim": 128,
        # epochs=10 (no 5): re-tuneo 2026-09-13 bajo protocolo comun, verificado
        # con 3 seeds (+0.0055, gana 3/3) para descartar que fuera el ruido de
        # ~0.003 entre corridas. cs_drop=0.5 y n_negativos=16 tambien "mejoraban"
        # pero por +0.0017 y +0.0016, dentro del ruido: no se adoptan.
        "epochs": 10,
        # peso_nota=2.0 ADOPTADO 2026-11-08 (experimentos 40 a 42): en la
        # perdida, cada lectura pesa su nota al cuadrado (normalizado a media
        # 1), en vez de pesar todas igual. Validacion: +0,0047 de NDCG@10,
        # 3/3 semillas, significativo por lector en las tres; la lineal da
        # +0,0032 y las potencias 3 y 4 no superan a la cuadratica por mas del
        # margen (+0,0011 y +0,0019). Baja algo el acierto en libros sin
        # historial (0,1565 -> 0,1538). Catalogo completo (validacion, semilla
        # 42, experimento 43): 0,0253 -> 0,0270.
        "peso_nota": 2.0,
    },
    "two_tower_regression": {
        "objetivo": "regression",
        "content_source": "resumen",
        "use_genero": True,
        # Categoricos adoptados 2026-09-14: esta variante nunca los habia
        # recibido (se incorporaron pensando en cold-start de ranking), asi que
        # la fila de regresion de la tabla maestra era otra ARQUITECTURA, no
        # solo otro objetivo. Al agregarlos: NDCG 0.2015 -> 0.2265 (3/3 seeds),
        # hit_cold 0.0461 -> 0.1096 (2,4x) y RMSE practicamente igual
        # (1.8339 -> 1.8323) -- que es la metrica que esta variante optimiza.
        # Mejora el ranking sin pagar nada en su objetivo propio.
        # l2 = 0.0: es lo que EFECTIVAMENTE corrio. Hasta el 2026-09-21 el l2
        # del Two-Tower no tenia ningun efecto (TwoTower.compute_loss no sumaba
        # los terminos de regularizacion), asi que el 0.001 "elegido contra
        # RMSE" fue una eleccion entre valores que no hacian nada -- de ahi
        # el "ruido y mezclado por seed". Con 0.0 esta fila se reproduce igual.
        "use_autor": True,
        "use_editorial": True,
        "cs_drop": 0.3,
        "emb_dim": 128,
        "epochs": 10,
        "l2": 0.0,
    },
    # Hibrido ADOPTADO 2026-11-08 (experimentos 41 a 43): los libros sin
    # interacciones en el entrenamiento los ordena el Two-Tower solo y, en el
    # resto, se promedian con igual peso los percentiles de ALS y del
    # Two-Tower. Antes: {"umbral": 10} (Two-Tower hasta 10 interacciones y ALS
    # solo en el resto). Validacion: +0,0064 de NDCG@10 contra la conmutacion
    # con el mismo Two-Tower y +0,0072 contra el hibrido anterior, 3/3
    # semillas; la grilla umbral x peso es plana (las 16 combinaciones a menos
    # de 0,003 de la mejor) y esta es la mas simple (umbral minimo, pesos
    # iguales) y la de mayor acierto en libros nuevos. En catalogo completo
    # (experimento 43) tambien supera al anterior: 0,0303 -> 0,0323.
    "router": {"modo": "mixto", "umbral": 0, "peso_cf": 0.5},
}


def cargar_datos(split: str = "test", comun: bool = True):
    """Devuelve (entrenamiento, evaluacion, universo_libros).

    split="test"       -> train / test        (evaluacion final, UNA sola vez)
    split="validation" -> train_tune / validation (para elegir hiperparametros)

    `comun=True` (default) usa los archivos del protocolo comun. Poner False
    solo para reproducir los numeros previos al 2026-09-09.
    """
    assert split in ("test", "validation"), split
    sufijo = "_comun" if comun else ""
    par = {"test": ("train", "test"), "validation": ("train_tune", "validation")}[split]
    entrenamiento = pd.read_parquet(PROCESSED_DIR / f"{par[0]}{sufijo}.parquet")
    evaluacion = pd.read_parquet(PROCESSED_DIR / f"{par[1]}{sufijo}.parquet")
    universo = pd.read_parquet(PROCESSED_DIR / "universo.parquet")["id_libro"].tolist()
    return entrenamiento, evaluacion, universo


# VARIANTES de configuracion (2026-09-21). Con la variable de entorno
# CONFIG_VARIANTE=<nombre>, crear_modelo aplica sus overrides encima de
# CONFIG_FINAL -- tambien al Two-Tower interno del router, que se construye con
# crear_modelo -- y dir_resultados() apunta a resultados/<nombre>/, asi que una
# corrida de variante nunca pisa los CSV de la config final. Sin la variable,
# nada cambia.
#
# Asi se midio la "candidata" antes de adoptarla (sus resultados son hoy la
# tabla v8). "previa" reproduce la config de la tabla v7, archivada en
# resultados/historico/v7/.
VARIANTES = {
    # la config de la tabla v7 (resultados/historico/v7/): sin L2 en el
    # Two-Tower, content-based de solo resumen ordenado por la puntuacion
    # predicha y conmutacion pura con umbral 10
    "previa": {
        "two_tower": {"l2": 0.0, "peso_nota": None},
        "content_based": {"ranking": "rating", "pesos_atributos": None},
        "router": {"modo": "switch", "umbral": 10},
    },
    # la config anterior al 2026-11-08 (Two-Tower sin ponderar y conmutacion
    # pura con umbral 10); sus resultados estan en resultados/historico/v9_tt_sin_ponderar/
    "v9_tt_sin_ponderar": {
        "two_tower": {"peso_nota": None},
        "router": {"modo": "switch", "umbral": 10},
    },
}


def variante_activa() -> str | None:
    v = os.environ.get("CONFIG_VARIANTE") or None
    if v is not None and v not in VARIANTES:
        raise ValueError(f"CONFIG_VARIANTE={v!r} no existe; opciones: {sorted(VARIANTES)}")
    return v


def dir_resultados() -> Path:
    """Donde escriben los experimentos: resultados/ o, con una variante
    activa, resultados/<variante>/."""
    v = variante_activa()
    destino = RESULTADOS_DIR / v if v else RESULTADOS_DIR
    destino.mkdir(parents=True, exist_ok=True)
    return destino


def crear_modelo(nombre: str, seed: int = 42, **overrides):
    """Instancia un modelo con su config final. `overrides` permite ablations
    sin duplicar el resto de la config (ej. crear_modelo("two_tower",
    use_autor=False) para medir el aporte del autor).

    `criticas_variant` NO se resuelve solo: lo tiene que pasar quien llama,
    segun el split -- "tune" para elegir hiperparametros con validation,
    "final" (el default de los modelos) para test. Los scripts de
    experimentos lo hacen; ver el fix de fuga temporal en
    content_based.build_criticas_embeddings_cache. Con `content_source=
    "resumen"` (la config final de los tres modelos de contenido) no cambia
    nada: el resumen no tiene componente temporal.
    """
    v = variante_activa()
    cfg = {**CONFIG_FINAL[nombre], **(VARIANTES[v].get(nombre, {}) if v else {}), **overrides}

    if nombre == "popularity":
        from src.models.popularity import PopularityRecommender

        return PopularityRecommender(**cfg)
    if nombre == "aleatorio":
        from src.models.aleatorio import AleatorioRecommender

        return AleatorioRecommender(seed=seed, **cfg)
    if nombre == "user_knn":
        from src.models.user_knn import UserKNNRecommender

        return UserKNNRecommender(seed=seed, **cfg)
    if nombre in ("baseline_only", "pmf", "nmf", "svdpp", "svd"):
        from src.models.surprise_models import SurpriseRecommender

        return SurpriseRecommender(seed=seed, **cfg)
    if nombre == "bpr_mf":
        from src.models.bpr_mf import BPRMFRecommender

        return BPRMFRecommender(seed=seed, **cfg)
    if nombre == "ease":
        from src.models.ease import EASERecommender

        return EASERecommender(seed=seed, **cfg)
    if nombre == "item_knn":
        from src.models.item_knn import ItemKNNRecommender

        return ItemKNNRecommender(seed=seed, **cfg)
    if nombre.startswith("cf_classic"):
        from src.models.cf_classic import CFClassicRecommender

        return CFClassicRecommender(seed=seed, **cfg)
    if nombre == "content_based":
        from src.models.content_based import ContentBasedRecommender

        return ContentBasedRecommender(**cfg)
    if nombre.startswith("neural_cf"):
        from src.models.neural_cf import NeuralCFRecommender

        return NeuralCFRecommender(seed=seed, **cfg)
    if nombre.startswith("two_tower"):
        from src.models.two_tower import TwoTowerRecommender

        return TwoTowerRecommender(seed=seed, **cfg)
    if nombre == "router":
        from src.models.router import RouterRecommender

        return RouterRecommender(seed=seed, **cfg)
    raise ValueError(f"Modelo desconocido: {nombre}")


def crear_hibrido(cf, tt, seed: int = 42, **overrides):
    """El hibrido de la configuracion final sobre un ALS y un Two-Tower ya
    entrenados (asi un experimento evalua los tres sin reentrenar). Los
    experimentos lo construyen desde aca y no con RouterRecommender(umbral=10,
    ...) a mano, para que un cambio de la config del hibrido llegue a todos.
    `overrides` permite los controles (otro modo, otro umbral)."""
    from src.models.router import RouterRecommender

    v = variante_activa()
    cfg = {**CONFIG_FINAL["router"], **(VARIANTES[v].get("router", {}) if v else {}), **overrides}
    return RouterRecommender(seed=seed, cf=cf, tt=tt, **cfg)


MODELOS_TABLA_MAESTRA = [
    # ordenados por familia (2026-09-21)
    "aleatorio", "popularity",                            # sin personalizar
    "item_knn", "user_knn",                               # vecindad
    "baseline_only", "pmf", "nmf", "svd",                 # factorizacion que predice la nota
    # ranking implicito. cf_classic rankea con ALS (en la tesis se llama "ALS";
    # su SVD para la nota es la fila "svd", separada el 2026-09-24)
    "cf_classic", "bpr_mf", "ease",
    "neural_cf_regression", "neural_cf_ranking",          # neuronales solo con IDs
    "content_based",                                      # contenido
    "two_tower_regression", "two_tower", "router",        # modelo propuesto y router
]
