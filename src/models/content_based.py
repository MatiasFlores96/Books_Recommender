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

import time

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
UNIVERSO_PATH = PROCESSED_DIR / "universo.parquet"
# Atributos categoricos del libro que puede sumar el content-based (ver
# `pesos_atributos`). El orden fija el orden de las sumas de punto flotante.
ATRIBUTOS_LIBRO = ("autor", "editorial", "genero")


def build_embeddings_cache(batch_size: int = 32, max_seq_length: int | None = None) -> None:
    """Genera y cachea los embeddings de `resumen` (una sola vez, ~40 min en CPU
    sobre ~50k resumenes -- no correr en cada experimento, solo cuando cambien
    los datos).

    `max_seq_length` (2026-09-17): sentence-transformers deja este modelo en 128
    tokens por defecto, y medido sobre una muestra de 3.000 resumenes el 69,6%
    los excede -- **se descarta el 38,4% del texto**. El modelo esta basado en
    XLM-RoBERTa y admite hasta 512, donde solo el 0,8% excede y se pierde el
    0,6%. Pasar 512 genera la variante completa.

    La variante se guarda en ARCHIVOS APARTE (`embeddings_resumen_512.*`), no
    sobre los de 128: hace falta conservar la baseline para poder comparar, y
    sobreescribirla destruiria el punto de referencia sin dejar rastro."""
    from sentence_transformers import SentenceTransformer

    libros = pd.read_parquet(PROCESSED_DIR / "libros.parquet")
    con_resumen = libros[libros["resumen"].notna()].reset_index(drop=True)

    model = SentenceTransformer(MODEL_NAME)
    if max_seq_length is not None:
        model.max_seq_length = max_seq_length
    emb_path, idx_path = (EMBEDDINGS_PATH, EMBEDDINGS_INDEX_PATH)
    if max_seq_length is not None and max_seq_length != 128:
        emb_path = PROCESSED_DIR / f"embeddings_resumen_{max_seq_length}.npy"
        idx_path = PROCESSED_DIR / f"embeddings_resumen_{max_seq_length}_index.parquet"
    print(f"Embediendo {len(con_resumen)} resumenes con {MODEL_NAME} "
          f"(max_seq_length={model.max_seq_length}) -> {emb_path.name}...")

    embeddings = model.encode(
        con_resumen["resumen"].tolist(), batch_size=batch_size, show_progress_bar=True
    )
    # norma unitaria -> el producto punto es directamente similaridad coseno
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, embeddings.astype(np.float32))
    con_resumen[["id_libro"]].to_parquet(idx_path, index=False)
    print(f"Guardado: {emb_path} {embeddings.shape}")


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

    # ids refrescados desde criticas.parquet: el indice guardado puede ser
    # anterior a la seudonimizacion (ver _indice_por_critica).
    indice = _indice_por_critica()
    pares_critica = list(zip(indice["id_lector"], indice["id_libro"]))
    for split_nombre, emb_path, idx_path in [
        ("train", CRITICAS_EMBEDDINGS_PATH, CRITICAS_EMBEDDINGS_INDEX_PATH),
        ("train_tune", CRITICAS_TUNE_EMBEDDINGS_PATH, CRITICAS_TUNE_EMBEDDINGS_INDEX_PATH),
    ]:
        split = pd.read_parquet(PROCESSED_DIR / f"{split_nombre}.parquet")
        pares_split = set(zip(split["id_lector"], split["id_libro"]))
        mask = np.array([p in pares_split for p in pares_critica])
        _verificar_pares(mask, f"agregado/{split_nombre}")
        print(
            f"[{split_nombre}] criticas con par en el split: {mask.sum()}/{len(mask)} "
            f"({indice.loc[mask, 'id_libro'].nunique()} libros)"
        )
        _agregar_y_guardar(embs[mask], indice["id_libro"].to_numpy()[mask], emb_path, idx_path)


def _indice_por_critica() -> pd.DataFrame:
    """Indice del cache por critica, con id_lector/id_libro REFRESCADOS desde
    `criticas.parquet`.

    Por que hace falta (2026-09-14): el cache se construyo el 2026-09-09 y la
    seudonimizacion corrio el 2026-09-10, asi que el indice guardado tiene los
    id_lector viejos (nombres de usuario) mientras el resto del pipeline ya usa
    `L<n>`. Filtrar por par (lector, libro) contra un split actual daba
    interseccion CERO y escribia embeddings vacios sin avisar. `id_critica` es
    estable, asi que se re-derivan los ids desde la tabla actual.

    Los agregados generados ANTES de la seudonimizacion no estan mal: el filtro
    se aplico cuando ambos lados estaban en el espacio viejo, y quedan
    indexados por id_libro, que no cambio."""
    indice = pd.read_parquet(CRITICAS_POR_CRITICA_IDX_PATH)
    criticas = pd.read_parquet(PROCESSED_DIR / "criticas.parquet")
    actual = criticas.set_index("id_critica")[["id_lector", "id_libro", "rating"]]
    falta = ~indice["id_critica"].isin(actual.index)
    assert not falta.any(), f"{falta.sum()} criticas del cache ya no estan en criticas.parquet"
    refrescado = actual.loc[indice["id_critica"]].reset_index()
    return refrescado


def _verificar_pares(usable, contexto: str) -> None:
    """Falla ruidosamente si el filtro por par no matcheo casi nada -- es el
    sintoma de ids desalineados (ver _indice_por_critica)."""
    if usable.sum() < 0.5 * len(usable):
        raise RuntimeError(
            f"{contexto}: solo {usable.sum():,}/{len(usable):,} criticas con par en el split. "
            "Sintoma tipico de ids desalineados entre el cache y los splits."
        )


def build_criticas_polaridad_cache() -> None:
    """Agregado de criticas por libro SEPARADO POR POLARIDAD (2026-09-14).

    Motivacion: el agregado normal promedia todas las criticas de un libro en
    un solo vector, asi que la resena de 2/10 y la de 10/10 se cancelan. El
    desvio de rating DENTRO de un mismo libro es 1,53 (mediana, libros con >=3
    criticas usables), o sea que hay polaridad real que el promedio destruye.
    Se sabe ademas que el texto la contiene: la validacion de H4 dio
    correlacion sentimiento-rating de 0,564.

    Representacion: dos centroides concatenados, [positivas | negativas], de
    768d cada uno -> 1536d. El corte se toma en la MEDIA de los ratings de las
    criticas usables del split (no un umbral a dedo, y calculado solo con
    datos de entrenamiento). Un libro sin criticas de un lado lleva ceros en
    esa mitad -- mismo criterio de fallback que usa `load_content("ambos")`.

    Reusa `embeddings_criticas_por_critica.npy`: no reencodea nada. Mantiene
    el mismo filtro anti-fuga por par (lector, libro) que el agregado normal.
    """
    assert CRITICAS_POR_CRITICA_EMB_PATH.exists(), (
        "falta el cache por critica; correr build_criticas_embeddings_cache primero"
    )
    embs = np.load(CRITICAS_POR_CRITICA_EMB_PATH)
    indice = _indice_por_critica()

    pares_critica = list(zip(indice["id_lector"], indice["id_libro"]))
    for split_nombre, salida in [("train", "polaridad"), ("train_tune", "polaridad_tune")]:
        split = pd.read_parquet(PROCESSED_DIR / f"{split_nombre}.parquet")
        pares_split = set(zip(split["id_lector"], split["id_libro"]))
        en_split = np.array([p in pares_split for p in pares_critica])
        _verificar_pares(en_split, f"polaridad/{split_nombre}")
        usable = en_split & indice["rating"].notna().to_numpy()

        r = indice.loc[usable, "rating"].to_numpy()
        corte = float(r.mean())
        libros = indice.loc[usable, "id_libro"].to_numpy()
        e = embs[usable]
        pos, neg = r >= corte, r < corte
        print(f"[{split_nombre}] criticas usables con rating: {usable.sum():,} | corte={corte:.2f} "
              f"| positivas {pos.sum():,} negativas {neg.sum():,}")

        # union de libros que aparecen de cualquiera de los dos lados
        todos = sorted(set(libros))
        idx = {b: i for i, b in enumerate(todos)}
        dim = embs.shape[1]
        out = np.zeros((len(todos), 2 * dim), dtype=np.float32)
        for mitad, mask in enumerate((pos, neg)):
            if not mask.any():
                continue
            agg = pd.DataFrame(e[mask], index=libros[mask]).groupby(level=0).mean()
            filas = np.array([idx[b] for b in agg.index])
            out[filas, mitad * dim : (mitad + 1) * dim] = agg.to_numpy().astype(np.float32)
        con_ambas = ((out[:, :dim] != 0).any(1) & (out[:, dim:] != 0).any(1)).sum()
        print(f"  libros: {len(todos):,} | con ambos centroides: {con_ambas:,} "
              f"({100*con_ambas/len(todos):.1f}%)")
        np.save(PROCESSED_DIR / f"embeddings_criticas_{salida}.npy", out)
        pd.DataFrame({"id_libro": todos}).to_parquet(
            PROCESSED_DIR / f"embeddings_criticas_{salida}_index.parquet", index=False
        )
        print(f"  guardado embeddings_criticas_{salida}.npy {out.shape}")


def build_user_criticas_profile_cache() -> None:
    """Perfil de lector a partir de LO QUE EL LECTOR ESCRIBIO (2026-09-14).

    El uso de criticas como representacion del ITEM fracasa por una razon
    estructural medida: de los 2.516 libros cold de test, **0** tienen una
    critica usable (un libro sin interacciones en train no puede tener
    criticas de pares en train). Del lado del LECTOR el dato es el espejo:
    86,6% de los usuarios de test tienen al menos una critica propia usable,
    con mediana de 8. Esta funcion agrega los embeddings de las criticas que
    cada lector escribio (mismo filtro anti-fuga por par).

    Guarda un parquet con una fila por lector, que TwoTowerRecommender carga
    con user_content_source="criticas".
    """
    assert CRITICAS_POR_CRITICA_EMB_PATH.exists(), "falta el cache por critica"
    embs = np.load(CRITICAS_POR_CRITICA_EMB_PATH)
    indice = _indice_por_critica()
    pares_critica = list(zip(indice["id_lector"], indice["id_libro"]))

    for split_nombre, salida in [("train", "perfil_lector_criticas"),
                                 ("train_tune", "perfil_lector_criticas_tune")]:
        split = pd.read_parquet(PROCESSED_DIR / f"{split_nombre}.parquet")
        pares_split = set(zip(split["id_lector"], split["id_libro"]))
        mask = np.array([p in pares_split for p in pares_critica])
        _verificar_pares(mask, f"perfil_lector/{split_nombre}")
        lectores = indice.loc[mask, "id_lector"].to_numpy()
        agg = pd.DataFrame(embs[mask], index=lectores).groupby(level=0).mean()
        print(f"[{split_nombre}] lectores con perfil de criticas: {len(agg):,} "
              f"(de {mask.sum():,} criticas usables)")
        np.save(PROCESSED_DIR / f"{salida}.npy", agg.to_numpy().astype(np.float32))
        pd.DataFrame({"id_lector": agg.index}).to_parquet(
            PROCESSED_DIR / f"{salida}_index.parquet", index=False
        )
        print(f"  guardado {salida}.npy {agg.shape}")


class ContentBasedRecommender(BaseRecommender):
    """content_source: "resumen" | "criticas_texto" | "ambos" -- mismo
    ablation de fuentes de contenido que two_tower.py (plan, seccion 6.3),
    para no dejar la conclusion de H4 apoyada en un solo modelo."""

    def __init__(self, content_source: str = "resumen", criticas_variant: str = "final",
                 ranking: str = "rating", pesos_atributos: dict | None = None):
        self.content_source = content_source
        # pesos_atributos (2026-11-06, experimentos/36): agrega al vector de
        # cada libro la codificacion one-hot de su autor, su editorial y su
        # genero, cada bloque multiplicado por la raiz de su peso. Con el perfil
        # del lector (suma de los vectores de sus libros ponderada por la nota),
        # el puntaje de un candidato suma, por cada atributo, peso x (suma de las
        # notas que el lector les dio a sus libros con el mismo valor). Asi el
        # content-based usa la misma informacion de contenido que la torre del
        # libro del Two-Tower (resumen, genero, autor y editorial) y solo le
        # falta la senal colaborativa. Solo con ranking="perfil". None (default):
        # sin atributos, exactamente el modelo publicado.
        pesos_atributos = dict(pesos_atributos or {})
        desconocidos = set(pesos_atributos) - set(ATRIBUTOS_LIBRO)
        assert not desconocidos, f"atributos desconocidos: {desconocidos}"
        self.pesos_atributos = {
            a: float(pesos_atributos[a]) for a in ATRIBUTOS_LIBRO if pesos_atributos.get(a)
        }
        assert not self.pesos_atributos or ranking == "perfil", (
            "pesos_atributos solo tiene sentido con ranking='perfil'"
        )
        self._codigo_libro: dict[str, dict[str, int]] = {}
        self._suma_lector: dict[str, dict[str, dict[int, float]]] = {}
        # ranking (2026-09-21): como se ORDENA para top-N (predict_rating no cambia).
        #   "rating" -> promedio de los ratings del lector ponderado por
        #               similitud y NORMALIZADO: una prediccion de rating. Es lo
        #               que produjo las tablas publicadas.
        #   "perfil" -> similitud al perfil del lector (centroide de sus libros
        #               ponderado por rating), el content-based estandar para
        #               top-N. La normalizacion descarta CUANTO se parece el
        #               candidato al historial y deja solo "que nota tienen los
        #               parecidos" -- el mismo motivo por el que item-kNN rankea
        #               con la suma sin normalizar. Medido (seed 42): NDCG@10
        #               0,1220 -> 0,1705 en validacion, 0,1402 -> 0,2025 en test.
        assert ranking in ("rating", "perfil"), ranking
        self.ranking = ranking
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

        if self.pesos_atributos:
            self._preparar_atributos(train, self.pesos_atributos)

    def _preparar_atributos(self, train: pd.DataFrame, atributos) -> None:
        """Por atributo: codigo entero de cada libro (sin valor -> sin codigo) y,
        por lector, la suma de las notas de sus libros con cada valor. Cuentan
        los mismos libros que entran en el perfil de resumen (los que tienen
        embedding)."""
        meta = pd.read_parquet(UNIVERSO_PATH).set_index("id_libro")
        usados = train[train["id_libro"].isin(self.libro_idx)]
        for a in atributos:
            valores = meta[a].dropna()
            codigos = {v: i for i, v in enumerate(sorted(valores.unique()))}
            self._codigo_libro[a] = {b: codigos[v] for b, v in valores.items()}
            cod = usados["id_libro"].map(self._codigo_libro[a])
            sumas = usados.assign(cod=cod).dropna(subset=["cod"]).groupby(
                ["id_lector", "cod"])["rating"].sum()
            por_lector: dict[str, dict[int, float]] = {}
            for (lector, c), s in sumas.items():
                por_lector.setdefault(lector, {})[int(c)] = float(s)
            self._suma_lector[a] = por_lector

    def _suma_atributo(self, atributo: str, id_lector: str, candidatos: list[str]) -> np.ndarray:
        """Suma de las notas que el lector dio a sus libros con el mismo valor
        del atributo que cada candidato (0 si no leyo ninguno o si el candidato
        no tiene valor)."""
        sumas = self._suma_lector[atributo].get(id_lector, {})
        cod = self._codigo_libro[atributo]
        return np.array([sumas.get(cod.get(c, -1), 0.0) for c in candidatos], dtype=np.float64)

    def _bloques(self, id_lector: str, candidatos: list[str]):
        """Los bloques del puntaje de ranking "perfil" por separado: el del
        resumen (alineado a `candidatos`, -inf sin embedding), la mascara de
        candidatos con embedding y la suma por atributo de esos candidatos.
        None si el lector no tiene historial. Mismas operaciones que `_scores`,
        para que el barrido de pesos de experimentos/36 reproduzca el modelo
        sin reentrenarlo."""
        idxs_rated = self.lector_libros.get(id_lector)
        if idxs_rated is None:
            return None
        idxs_cand = np.array([self.libro_idx.get(c, -1) for c in candidatos])
        validos = idxs_cand >= 0
        if not validos.any():
            return None
        resumen = np.full(len(candidatos), -np.inf, dtype=np.float32)
        emb_rated = self.embeddings[idxs_rated]
        ratings_rated = self.lector_ratings[id_lector]
        resumen[validos] = self.embeddings[idxs_cand[validos]] @ (ratings_rated @ emb_rated)
        cand_validos = [c for c, v in zip(candidatos, validos) if v]
        sumas = {a: self._suma_atributo(a, id_lector, cand_validos) for a in self._suma_lector}
        return resumen, validos, sumas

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

        if para_ranking and self.ranking == "perfil":
            scores[validos] = emb_cand @ (ratings_rated @ emb_rated)
            if self.pesos_atributos:
                cand_validos = [c for c, v in zip(candidatos, validos) if v]
                for a, peso in self.pesos_atributos.items():
                    suma = self._suma_atributo(a, id_lector, cand_validos)
                    scores[validos] += (peso * suma).astype(np.float32)
            return scores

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



SENTIMIENTO_POR_CRITICA_PATH = PROCESSED_DIR / "sentimiento_por_critica.parquet"


def build_sentimiento_cache(bloque: int = 2000) -> None:
    """Sentimiento de cada critica con pysentimiento (2026-09-17).

    Por que existe: las seis representaciones de criticas probadas hasta ahora
    usan el TEXTO como vector de 768 dimensiones. Esta es una hipotesis
    distinta -- que la señal de preferencia que hay en el texto sea
    esencialmente UNIDIMENSIONAL (le gusto / no le gusto) y que 768 dimensiones
    la diluyan entre ejes que no hablan de preferencia.

    Respaldo previo: la validacion de H4 (2026-08-31) midio correlacion
    sentimiento-rating de 0,564, con rating promedio monotono por etiqueta
    (NEG 5.64, NEU 7.04, POS 8.15). Esa señal esta medida y nunca se uso en un
    modelo. Y el resultado de la ventana de contexto (2026-09-17) apunta en la
    misma direccion: ampliar el texto de entrada de 128 a 512 tokens no cambia
    nada, o sea que la señal que el modelo extrae del contenido es GRUESA.

    Se cachea por critica (no agregado) para poder agregar despues bajo
    cualquier filtro de pares sin volver a correr el modelo, igual que el cache
    de embeddings por critica. ~108 min en CPU sobre 105.401 criticas.
    """
    from pysentimiento import create_analyzer

    criticas = pd.read_parquet(PROCESSED_DIR / "criticas.parquet")
    criticas = criticas[criticas["texto"].str.len() > 0].reset_index(drop=True)
    print(f"Analizando sentimiento de {len(criticas)} criticas (es)...", flush=True)

    analyzer = create_analyzer(task="sentiment", lang="es")
    # `predict()` de pysentimiento 0.7.3 NO acepta batch_size -- su firma es
    # (inputs, context, target, preprocess_context). Se trocea a mano para
    # poder mostrar avance y no construir una lista de 105k salidas de una.
    textos = criticas["texto"].tolist()
    salida = []
    t0 = time.time()
    for ini in range(0, len(textos), bloque):
        salida.extend(analyzer.predict(textos[ini : ini + bloque]))
        hechas = len(salida)
        tasa = hechas / max(time.time() - t0, 1e-9)
        print(f"  {hechas:,}/{len(textos):,}  ({tasa:.1f}/s, faltan "
              f"{(len(textos)-hechas)/max(tasa,1e-9)/60:.0f} min)", flush=True)

    d = pd.DataFrame({
        "id_critica": criticas["id_critica"],
        "neg": [o.probas["NEG"] for o in salida],
        "neu": [o.probas["NEU"] for o in salida],
        "pos": [o.probas["POS"] for o in salida],
    })
    # polaridad en [-1, 1]: escalar unico, que es justamente la hipotesis
    d["polaridad"] = d["pos"] - d["neg"]
    d.to_parquet(SENTIMIENTO_POR_CRITICA_PATH, index=False)
    print(f"Guardado: {SENTIMIENTO_POR_CRITICA_PATH} {d.shape}")
    print(f"  polaridad media {d.polaridad.mean():+.3f} | "
          f"negativas {(d.polaridad < -0.2).mean():.1%} | positivas {(d.polaridad > 0.2).mean():.1%}")


def build_sentimiento_por_libro() -> None:
    """Agrega el sentimiento por LIBRO bajo el filtro anti-fuga por par, en las
    dos variantes (train para test, train_tune para validation).

    Dos columnas por libro, no una:
      - `polaridad`: promedio de la polaridad de sus criticas usables
      - `tiene`:     1 si tiene al menos una critica usable, 0 si no

    El indicador NO es decorativo. Sin el, un libro sin criticas tendria
    polaridad 0, que es indistinguible de "tiene criticas y son neutras". Con
    el, el modelo puede aprender a ignorar la polaridad cuando no hay dato --
    que es exactamente la situacion de los libros frios, donde ya sabemos que
    no hay criticas utilizables (0 de 2.516).
    """
    assert SENTIMIENTO_POR_CRITICA_PATH.exists(), "correr build_sentimiento_cache primero"
    sent = pd.read_parquet(SENTIMIENTO_POR_CRITICA_PATH).set_index("id_critica")["polaridad"]
    indice = _indice_por_critica()
    indice["polaridad"] = indice["id_critica"].map(sent)
    pares = list(zip(indice["id_lector"], indice["id_libro"]))

    universo = pd.read_parquet(PROCESSED_DIR / "universo.parquet")["id_libro"]
    for split, sufijo in [("train", ""), ("train_tune", "_tune")]:
        s = pd.read_parquet(PROCESSED_DIR / f"{split}.parquet")
        pares_split = set(zip(s["id_lector"], s["id_libro"]))
        mask = np.array([p in pares_split for p in pares]) & indice["polaridad"].notna().to_numpy()
        _verificar_pares(mask, f"sentimiento/{split}")

        agg = indice.loc[mask].groupby("id_libro")["polaridad"].mean()
        d = pd.DataFrame({"id_libro": universo})
        d["polaridad"] = d["id_libro"].map(agg).fillna(0.0).astype("float32")
        d["tiene"] = d["id_libro"].isin(agg.index).astype("float32")
        d.to_parquet(PROCESSED_DIR / f"sentimiento_por_libro{sufijo}.parquet", index=False)
        print(f"[{split}] {int(d.tiene.sum()):,}/{len(d):,} libros del universo con sentimiento "
              f"({d.tiene.mean():.1%}) | polaridad media de los que tienen: "
              f"{d.loc[d.tiene == 1, 'polaridad'].mean():+.3f}")


if __name__ == "__main__":
    # Los cuatro caches de embeddings se generaban invocando las funciones con
    # `python -c "from ... import x; x()"`, que era lo que documentaba el README:
    # funciona, pero no se descubre leyendo el repositorio y es facil equivocarse
    # de orden (el de polaridad y el de perfil de lector dependen del cache por
    # critica). Con un punto de entrada explicito, `todos` los corre en el
    # orden correcto. (2026-09-17)
    import argparse

    ETAPAS = {
        "resumen": (build_embeddings_cache,
                    "embeddings del resumen editorial por libro (~45 min la primera vez)"),
        "resumen-512": (lambda: build_embeddings_cache(max_seq_length=512),
                        "idem pero con 512 tokens en vez de 128: recupera el 38% del texto que se descarta"),
        "criticas": (build_criticas_embeddings_cache,
                     "embeddings por critica + agregado por libro, filtrado por par (~1h40 la primera vez)"),
        "polaridad": (build_criticas_polaridad_cache,
                      "dos centroides por libro, positivas y negativas (reusa el cache por critica)"),
        "sentimiento": (lambda: (build_sentimiento_cache(), build_sentimiento_por_libro()),
                        "polaridad de cada critica y su agregado por libro (~108 min la primera vez)"),
        "perfil-lector": (build_user_criticas_profile_cache,
                          "perfil de cada lector a partir de lo que escribio (reusa el cache por critica)"),
    }

    ap = argparse.ArgumentParser(
        description="Genera los caches de embeddings que consumen content_based y two_tower.",
        epilog="Orden: resumen y criticas son independientes; polaridad, sentimiento y "
               "perfil-lector necesitan que `criticas` haya corrido antes.")
    ap.add_argument("etapa", nargs="?", choices=[*ETAPAS, "todos"], default="todos")
    args = ap.parse_args()

    for nombre in (ETAPAS if args.etapa == "todos" else [args.etapa]):
        fn, desc = ETAPAS[nombre]
        print(f"\n=== {nombre}: {desc} ===", flush=True)
        fn()
