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

from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

# Config final de cada modelo, elegida SIEMPRE en train_tune/validation,
# nunca mirando test. La referencia de cada eleccion esta en resultados.md.
CONFIG_FINAL = {
    "popularity": {},
    "item_knn": {"k": 2000, "shrink": 1000},
    "cf_classic": {},  # defaults ya tuneados en cf_classic.py
    "content_based": {"content_source": "resumen"},
    "neural_cf_ranking": {"objetivo": "ranking", "l2": 0.0, "epochs": 5},
    "neural_cf_regression": {"objetivo": "regression", "l2": 0.01, "epochs": 20},
    "two_tower": {
        "content_source": "resumen",
        "use_genero": True,
        "use_autor": True,
        "n_negativos": 8,
        "cs_drop": 0.3,
        "emb_dim": 128,
        "epochs": 5,
    },
    "two_tower_regression": {
        "objetivo": "regression",
        "content_source": "resumen",
        "use_genero": True,
        "cs_drop": 0.3,
        "emb_dim": 128,
        "epochs": 10,
        "l2": 0.001,
    },
    "router": {"umbral": 10},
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


def crear_modelo(nombre: str, seed: int = 42, **overrides):
    """Instancia un modelo con su config final. `overrides` permite ablations
    sin duplicar el resto de la config (ej. crear_modelo("two_tower",
    use_autor=False) para medir el aporte del autor).

    `criticas_variant` se resuelve solo segun el split: "tune" para elegir
    hiperparametros con validation, "final" para test -- ver el fix de fuga
    temporal en content_based.build_criticas_embeddings_cache.
    """
    cfg = {**CONFIG_FINAL[nombre], **overrides}

    if nombre == "popularity":
        from src.models.popularity import PopularityRecommender

        return PopularityRecommender(**cfg)
    if nombre == "item_knn":
        from src.models.item_knn import ItemKNNRecommender

        return ItemKNNRecommender(seed=seed, **cfg)
    if nombre == "cf_classic":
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


MODELOS_TABLA_MAESTRA = [
    "popularity",
    "content_based",
    "item_knn",
    "cf_classic",
    "neural_cf_regression",
    "neural_cf_ranking",
    "two_tower_regression",
    "two_tower",
    "router",
]
