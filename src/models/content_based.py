"""Content-based (plan, seccion 6.1 y 7): embeddings semanticos de `resumen`
(sentence-transformers, modelo multilingue) + similaridad de coseno.

predict_rating: "rating estimado por similaridad ponderada" (tabla 6.1 del
plan) -- para un candidato, promedio de los ratings que el lector ya dio a
otros libros, ponderado por la similaridad de coseno entre el candidato y
cada uno de esos libros. Solo cuentan similitudes positivas (un libro
disimil no debería tirar la prediccion para abajo, simplemente no aporta).

Puede recomendar libros sin ninguna interaccion en train (a diferencia de
CF/Popularidad) siempre que tengan `resumen` -- es el mecanismo detras de H3.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.base import BaseRecommender

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
EMBEDDINGS_PATH = PROCESSED_DIR / "embeddings_resumen.npy"
EMBEDDINGS_INDEX_PATH = PROCESSED_DIR / "embeddings_resumen_index.parquet"
CRITICAS_EMBEDDINGS_PATH = PROCESSED_DIR / "embeddings_criticas.npy"
CRITICAS_EMBEDDINGS_INDEX_PATH = PROCESSED_DIR / "embeddings_criticas_index.parquet"
CRITICAS_TUNE_EMBEDDINGS_PATH = PROCESSED_DIR / "embeddings_criticas_tune.npy"
CRITICAS_TUNE_EMBEDDINGS_INDEX_PATH = PROCESSED_DIR / "embeddings_criticas_tune_index.parquet"
CRITICAS_POR_CRITICA_EMB_PATH = PROCESSED_DIR / "embeddings_criticas_por_critica.npy"
CRITICAS_POR_CRITICA_IDX_PATH = PROCESSED_DIR / "embeddings_criticas_por_critica_index.parquet"
MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"


def build_embeddings_cache(batch_size: int = 32) -> None:
    """Genera y cachea los embeddings de `resumen` para todos los libros que
    lo tienen (una sola vez, ~40 min en CPU sobre ~50k resumenes -- no correr
    en cada experimento, solo cuando cambien los datos)."""
    from sentence_transformers import SentenceTransformer

    libros = pd.read_parquet(PROCESSED_DIR / "libros.parquet")
    con_resumen = libros[libros["resumen"].notna()].reset_index(drop=True)
    print(f"Embediendo {len(con_resumen)} resumenes con {MODEL_NAME}...")

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        con_resumen["resumen"].tolist(), batch_size=batch_size, show_progress_bar=True
    )
    # norma unitaria -> el producto punto es directamente similaridad coseno
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings.astype(np.float32))
    con_resumen[["id_libro"]].to_parquet(EMBEDDINGS_INDEX_PATH, index=False)
    print(f"Guardado: {EMBEDDINGS_PATH} {embeddings.shape}")


def _agregar_y_guardar(embs: np.ndarray, id_libros: np.ndarray, emb_path: Path, idx_path: Path) -> None:
    df = pd.DataFrame(embs, index=id_libros)
    agregado = df.groupby(level=0).mean()
    embeddings = agregado.to_numpy().astype(np.float32)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    np.save(emb_path, embeddings)
    pd.DataFrame({"id_libro": agregado.index}).to_parquet(idx_path, index=False)
    print(f"Guardado: {emb_path} {embeddings.shape}")


def build_criticas_embeddings_cache(batch_size: int = 64) -> None:
    """Embeddings de `criticas_texto`, agregados por libro (promedio de los
    embeddings de cada critica individual -- plan, tabla de ablation de
    fuentes de contenido, seccion 6.3).

    2026-09-09 (fuga temporal, ver resultados.md "Revision critica"): las
    criticas se scrapearon en 2026 y cubren TODO el periodo, incluidas las
    resenas de las propias interacciones de test (22% de las filas de test
    tenian su critica metida en el vector del libro). La fecha de la critica
    es relativa ("hace N anos"), asi que no se puede filtrar por fecha -- se
    filtra por PAR (lector, libro): solo entran las criticas cuyo par esta en
    el split de entrenamiento correspondiente. Como el mismo problema aplica
    al tuning (pares de 2023-24 en validacion), se generan DOS agregados:
    - `embeddings_criticas.npy`      -> pares en train (<=2024), para test.
    - `embeddings_criticas_tune.npy` -> pares en train_tune (<=2022), para
      elegir hiperparametros con validation.
    Para no encodear dos veces, el embedding de cada critica individual se
    cachea una sola vez en `embeddings_criticas_por_critica.npy` y despues se
    agrega por libro bajo cada filtro."""
    criticas = pd.read_parquet(PROCESSED_DIR / "criticas.parquet")
    criticas = criticas[criticas["texto"].str.len() > 0].reset_index(drop=True)

    if CRITICAS_POR_CRITICA_EMB_PATH.exists():
        embs = np.load(CRITICAS_POR_CRITICA_EMB_PATH)
        indice = pd.read_parquet(CRITICAS_POR_CRITICA_IDX_PATH)
        assert len(indice) == len(embs), "cache por critica inconsistente, borrarlo y regenerar"
        print(f"Cache por critica encontrado: {embs.shape}")
    else:
        from sentence_transformers import SentenceTransformer

        print(f"Embediendo {len(criticas)} criticas ({criticas['id_libro'].nunique()} libros) con {MODEL_NAME}...")
        model = SentenceTransformer(MODEL_NAME)
        embs = model.encode(
            criticas["texto"].tolist(), batch_size=batch_size, show_progress_bar=True
        ).astype(np.float32)
        indice = criticas[["id_critica", "id_lector", "id_libro"]].copy()
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        np.save(CRITICAS_POR_CRITICA_EMB_PATH, embs)
        indice.to_parquet(CRITICAS_POR_CRITICA_IDX_PATH, index=False)
        print(f"Guardado cache por critica: {CRITICAS_POR_CRITICA_EMB_PATH} {embs.shape}")

    pares_critica = list(zip(indice["id_lector"], indice["id_libro"]))
    for split_nombre, emb_path, idx_path in [
        ("train", CRITICAS_EMBEDDINGS_PATH, CRITICAS_EMBEDDINGS_INDEX_PATH),
        ("train_tune", CRITICAS_TUNE_EMBEDDINGS_PATH, CRITICAS_TUNE_EMBEDDINGS_INDEX_PATH),
    ]:
        split = pd.read_parquet(PROCESSED_DIR / f"{split_nombre}.parquet")
        pares_split = set(zip(split["id_lector"], split["id_libro"]))
        mask = np.array([p in pares_split for p in pares_critica])
        print(
            f"[{split_nombre}] criticas con par en el split: {mask.sum()}/{len(mask)} "
            f"({indice.loc[mask, 'id_libro'].nunique()} libros)"
        )
        _agregar_y_guardar(embs[mask], indice["id_libro"].to_numpy()[mask], emb_path, idx_path)


class ContentBasedRecommender(BaseRecommender):
    """content_source: "resumen" | "criticas_texto" | "ambos" -- mismo
    ablation de fuentes de contenido que two_tower.py (plan, seccion 6.3),
    para no dejar la conclusion de H4 apoyada en un solo modelo."""

    def __init__(self, content_source: str = "resumen", criticas_variant: str = "final"):
        self.content_source = content_source
        # "final" (pares en train) para test, "tune" (pares en train_tune)
        # para validation -- ver load_content / build_criticas_embeddings_cache.
        self.criticas_variant = criticas_variant
        self.embeddings: np.ndarray | None = None
        self.libro_idx: dict[str, int] = {}
        self.lector_libros: dict[str, np.ndarray] = {}
        self.lector_ratings: dict[str, np.ndarray] = {}
        self.media_global = 0.0

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        from src.models.two_tower import load_content

        self.embeddings, self.libro_idx = load_content(
            self.content_source, criticas_variant=self.criticas_variant
        )
        self.media_global = float(train["rating"].mean())

        for id_lector, grupo in train.groupby("id_lector"):
            idxs = [self.libro_idx[b] for b in grupo["id_libro"] if b in self.libro_idx]
            ratings = [
                r for b, r in zip(grupo["id_libro"], grupo["rating"]) if b in self.libro_idx
            ]
            if idxs:
                self.lector_libros[id_lector] = np.array(idxs)
                self.lector_ratings[id_lector] = np.array(ratings, dtype=np.float32)

    def _scores(self, id_lector: str, candidatos: list[str], para_ranking: bool = False) -> np.ndarray:
        """`para_ranking=True`: los candidatos SIN embedding van a -inf (fondo
        del ranking) en vez de al promedio global.

        2026-09-09: sin esto, un libro que el modelo NO puede puntuar recibia
        `media_global` (~7.5, un valor MEDIO) y le ganaba a la mayoria de los
        candidatos si puntuados, que suelen quedar por debajo. Medido sobre el
        test original: hit@10 de 0.4855 en los libros SIN embedding contra
        0.0614 en los que SI tenian -- 8x, puro artefacto. Inflaba las
        metricas de content_based, sobre todo su cold-start. Para
        `predict_rating` (RMSE) se mantiene `media_global`, que ahi si es el
        fallback correcto."""
        sin_senal = -np.inf if para_ranking else self.media_global
        scores = np.full(len(candidatos), sin_senal, dtype=np.float32)

        idxs_rated = self.lector_libros.get(id_lector)
        if idxs_rated is None:
            # lector sin historial util: nadie tiene señal, se devuelve un
            # valor constante (no -inf, que dejaria el ranking indefinido).
            return np.full(len(candidatos), self.media_global, dtype=np.float32)

        idxs_cand = np.array([self.libro_idx.get(c, -1) for c in candidatos])
        validos = idxs_cand >= 0
        if not validos.any():
            return np.full(len(candidatos), self.media_global, dtype=np.float32)

        emb_rated = self.embeddings[idxs_rated]
        ratings_rated = self.lector_ratings[id_lector]
        emb_cand = self.embeddings[idxs_cand[validos]]

        sims = emb_cand @ emb_rated.T
        pesos = np.clip(sims, 0, None)
        suma_pesos = pesos.sum(axis=1)

        pred = np.divide(
            pesos @ ratings_rated,
            np.clip(suma_pesos, 1e-8, None),
        )
        pred = np.where(suma_pesos > 1e-8, pred, self.media_global)

        scores[validos] = pred
        return scores

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        return float(self._scores(id_lector, [id_libro])[0])

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        scores = self._scores(id_lector, candidatos, para_ranking=True)
        orden = np.argsort(scores)[::-1][:k]
        return [candidatos[i] for i in orden]
