"""Two-Tower (nucleo del aporte de la tesis, plan seccion 6.2/6.3) -- arquitectura
adaptada de VG_Recommender (25_two_tower_search.py, PyTorch), portada a
Keras 3 backend torch (misma decision de stack que neural_cf.py, 2026-09-06).

Torre de item = embedding de ID + MLP sobre embedding de contenido (por
ahora `resumen`, via sentence-transformers -- mismo cache que usa
content_based.py). `cs_drop`: con esa probabilidad, durante entrenamiento se
pone en cero el embedding de ID del item, forzando al modelo a apoyarse en
el contenido -- simula cold-start en entrenamiento (idea tomada de
VG_Recommender). Un libro nunca visto en train (sin id_emb entrenado) se
puntua con `get_cold_start_emb`: mismas capas de contenido, id_vec en cero
-- es el mecanismo que permite puntuar candidatos cold-start (H2/H3),
algo que CF/Neural CF no pueden hacer.

Torre de usuario = embedding de ID simple (no hay features de lector en el
plan -- cold-start de USUARIO no es el foco de H2/H3, solo el de item).

Dos objetivos de entrenamiento sobre la misma arquitectura (plan, seccion
6.1, igual que neural_cf.py): "ranking" y "regression" (MSE directo contra
el rating 1-10, sin sampleo de negativos).

Migracion a `keras_rs` (2026-09-07, pedido del director de Matt): el
objetivo "ranking" ahora usa `keras_rs.losses.PairwiseLogisticLoss` -- BPR
de verdad (antes se aproximaba con BCE + negative sampling plano, sin ser
BPR realmente). Cada fila de entrenamiento es una LISTA por usuario (1
positivo + `n_negativos`), no un par suelto -- asi lo espera
PairwiseLogisticLoss (batch_size, list_size). La arquitectura de las torres
(ID + contenido + `cs_drop`) no cambio, solo como se arma el batch y la
funcion de perdida.

Colisiones accidentales (revision 2026-09-21): se usaba
`keras_rs.layers.RemoveAccidentalHits` para descartar el negativo sampleado
que coincide con el positivo de su fila, pero en keras_rs 0.2.1 esa capa NO
HACE NADA: suma +-1,2e-40 a los logits (su constante SMALLEST_FLOAT es un
positivo casi nulo, no un negativo enorme) y ademas compara cada fila contra
el positivo de la PRIMERA fila del batch (`ops.take` sin `axis`). Se quito la
llamada; el entrenamiento queda bit a bit igual al que produjo los
resultados. Lo que no se descarta es despreciable: 88 de 3.658.320 pares
(0,0024%) en train_comun con seed 42.
"regression" sigue igual (MSE directo, keras_rs no aporta nada ahi).
"""

from pathlib import Path

import keras
import keras_rs
import numpy as np
import pandas as pd
from keras import layers, regularizers

from src.models.base import BaseRecommender

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
RESUMEN_EMB_PATH = PROCESSED_DIR / "embeddings_resumen.npy"
RESUMEN_IDX_PATH = PROCESSED_DIR / "embeddings_resumen_index.parquet"
CRITICAS_EMB_PATH = PROCESSED_DIR / "embeddings_criticas.npy"
CRITICAS_IDX_PATH = PROCESSED_DIR / "embeddings_criticas_index.parquet"
UNIVERSO_PATH = PROCESSED_DIR / "universo.parquet"


def _load_embedding_source(emb_path: Path, idx_path: Path) -> tuple[np.ndarray, dict[str, int]]:
    if not emb_path.exists():
        raise FileNotFoundError(f"Falta {emb_path} -- correr el build_*_embeddings_cache() correspondiente.")
    embeddings = np.load(emb_path)
    indice = pd.read_parquet(idx_path)
    return embeddings, {b: i for i, b in enumerate(indice["id_libro"])}


def load_genero_onehot() -> tuple[np.ndarray, dict[str, int]]:
    """One-hot de `genero` (19 categorias limpias via GENERO_MAPPING en
    preprocessing.py, 0 nulos dentro del universo) -- feature ESTRUCTURAL
    que el Two-Tower ignora por completo hoy (solo usa ID + un embedding de
    texto libre). Se concatena al embedding de contenido elegido, ver
    `use_genero` en TwoTowerRecommender."""
    universo = pd.read_parquet(UNIVERSO_PATH)
    categorias = sorted(universo["genero"].dropna().unique())
    cat_idx = {c: i for i, c in enumerate(categorias)}
    onehot = np.zeros((len(universo), len(categorias)), dtype=np.float32)
    for pos, g in enumerate(universo["genero"]):
        if g in cat_idx:
            onehot[pos, cat_idx[g]] = 1.0
    return onehot, {b: i for i, b in enumerate(universo["id_libro"])}


def load_content(content_source: str, criticas_variant: str = "final") -> tuple[np.ndarray, dict[str, int]]:
    """content_source: "resumen" | "criticas_texto" | "ambos" (plan, tabla de
    ablation de fuentes de contenido, seccion 6.3). "ambos" concatena los dos
    vectores; un libro que solo tiene una de las dos fuentes usa vector cero
    en la que le falta (fallback, ver EDA/resultados.md).

    criticas_variant (2026-09-09, fix de fuga temporal -- ver
    content_based.build_criticas_embeddings_cache): "final" usa el agregado
    de criticas con par (lector, libro) en train (<=2024), para evaluar sobre
    test; "tune" usa el agregado con pares en train_tune (<=2022), para elegir
    hiperparametros con validation sin que las resenas del periodo de
    validacion entren en los vectores de los libros."""
    assert criticas_variant in ("final", "tune"), criticas_variant
    if criticas_variant == "final":
        crit_emb, crit_idx = CRITICAS_EMB_PATH, CRITICAS_IDX_PATH
    else:
        crit_emb = PROCESSED_DIR / "embeddings_criticas_tune.npy"
        crit_idx = PROCESSED_DIR / "embeddings_criticas_tune_index.parquet"

    if content_source == "resumen":
        return _load_embedding_source(RESUMEN_EMB_PATH, RESUMEN_IDX_PATH)
    if content_source == "resumen_512":
        # Mismo modelo y mismo texto, con la ventana de contexto en 512 en vez
        # de 128: recupera el 38,4% de los tokens que el default descarta.
        # Ver content_based.build_embeddings_cache(max_seq_length=512).
        return _load_embedding_source(
            PROCESSED_DIR / "embeddings_resumen_512.npy",
            PROCESSED_DIR / "embeddings_resumen_512_index.parquet",
        )
    if content_source == "criticas_texto":
        return _load_embedding_source(crit_emb, crit_idx)
    if content_source == "ambos":
        emb_r, idx_r = _load_embedding_source(RESUMEN_EMB_PATH, RESUMEN_IDX_PATH)
        emb_c, idx_c = _load_embedding_source(crit_emb, crit_idx)
        dim_r, dim_c = emb_r.shape[1], emb_c.shape[1]
        union = list(set(idx_r) | set(idx_c))
        combinado = np.zeros((len(union), dim_r + dim_c), dtype=np.float32)
        for pos, libro in enumerate(union):
            if libro in idx_r:
                combinado[pos, :dim_r] = emb_r[idx_r[libro]]
            if libro in idx_c:
                combinado[pos, dim_r:] = emb_c[idx_c[libro]]
        return combinado, {b: i for i, b in enumerate(union)}
    if content_source == "criticas_con_fallback":
        # 2026-09-08: content_source="criticas_texto" solo cubre 25.519 de
        # los 48.868 libros del universo (los que tienen resumen) -- el resto
        # queda invisible para el Two-Tower (sin score, al final del ranking
        # siempre, aunque el lector SI lo haya puntuado en test). Mismo
        # modelo/dimension para ambas fuentes (768d), asi que es valido usar
        # criticas donde hay, y caer a resumen donde no -- cobertura completa
        # del universo sin mezclar espacios de embeddings incompatibles.
        emb_r, idx_r = _load_embedding_source(RESUMEN_EMB_PATH, RESUMEN_IDX_PATH)
        emb_c, idx_c = _load_embedding_source(crit_emb, crit_idx)
        assert emb_r.shape[1] == emb_c.shape[1], "dimensiones incompatibles entre fuentes"
        union = list(set(idx_r) | set(idx_c))
        combinado = np.zeros((len(union), emb_c.shape[1]), dtype=np.float32)
        for pos, libro in enumerate(union):
            if libro in idx_c:
                combinado[pos] = emb_c[idx_c[libro]]
            else:
                combinado[pos] = emb_r[idx_r[libro]]
        return combinado, {b: i for i, b in enumerate(union)}
    if content_source in ("criticas_polaridad", "ambos_polaridad"):
        # Dos centroides por libro ([positivas|negativas], 1536d) en vez de un
        # promedio unico -- ver content_based.build_criticas_polaridad_cache.
        sufijo = "polaridad" if criticas_variant == "final" else "polaridad_tune"
        emb_p, idx_p = _load_embedding_source(
            PROCESSED_DIR / f"embeddings_criticas_{sufijo}.npy",
            PROCESSED_DIR / f"embeddings_criticas_{sufijo}_index.parquet",
        )
        if content_source == "criticas_polaridad":
            return emb_p, idx_p
        emb_r, idx_r = _load_embedding_source(RESUMEN_EMB_PATH, RESUMEN_IDX_PATH)
        dim_r, dim_p = emb_r.shape[1], emb_p.shape[1]
        union = list(set(idx_r) | set(idx_p))
        combinado = np.zeros((len(union), dim_r + dim_p), dtype=np.float32)
        for pos, libro in enumerate(union):
            if libro in idx_r:
                combinado[pos, :dim_r] = emb_r[idx_r[libro]]
            if libro in idx_p:
                combinado[pos, dim_r:] = emb_p[idx_p[libro]]
        return combinado, {b: i for i, b in enumerate(union)}
    raise ValueError(f"content_source desconocido: {content_source}")


def load_sentimiento(criticas_variant: str = "final") -> tuple[np.ndarray, dict[str, int]]:
    """Sentimiento agregado por libro: dos columnas, polaridad e indicador de
    presencia. Ver content_based.build_sentimiento_por_libro para por que son
    dos y no una (sin el indicador, "sin criticas" es indistinguible de
    "criticas neutras")."""
    sufijo = "" if criticas_variant == "final" else "_tune"
    d = pd.read_parquet(PROCESSED_DIR / f"sentimiento_por_libro{sufijo}.parquet")
    return (d[["polaridad", "tiene"]].to_numpy(dtype=np.float32),
            {b: i for i, b in enumerate(d["id_libro"])})


def load_user_criticas_profile(
    lector_idx: dict[str, int], criticas_variant: str = "final"
) -> np.ndarray:
    """Perfil de lector a partir de lo que ESCRIBIO (2026-09-14), alineado al
    orden de `lector_idx`. Lector sin criticas usables -> vector cero, igual
    criterio que build_user_content_profile. Ver
    content_based.build_user_criticas_profile_cache para como se construye."""
    sufijo = "" if criticas_variant == "final" else "_tune"
    emb = np.load(PROCESSED_DIR / f"perfil_lector_criticas{sufijo}.npy")
    idx = pd.read_parquet(PROCESSED_DIR / f"perfil_lector_criticas{sufijo}_index.parquet")
    por_lector = {l: i for i, l in enumerate(idx["id_lector"])}
    # Mismo modo de falla que content_based._verificar_pares: si el indice del
    # cache quedo con ids de otro estado de seudonimizacion (se construyo antes
    # de correr anonimizar), NINGUN lector matchea y la torre de usuario
    # entrena con vectores cero sin ningun error -- y el resultado parece un
    # empate con la base. Con los datos actuales la cobertura es ~96%.
    encontrados = sum(1 for lector in lector_idx if lector in por_lector)
    if lector_idx and encontrados < 0.5 * len(lector_idx):
        raise RuntimeError(
            f"perfil_lector_criticas{sufijo}: solo {encontrados:,}/{len(lector_idx):,} "
            "lectores de train tienen perfil. Sintoma tipico de ids desalineados "
            "entre el cache y los splits: regenerar con "
            "`python -m src.models.content_based perfil-lector`."
        )
    perfiles = np.zeros((len(lector_idx), emb.shape[1]), dtype=np.float32)
    for lector, fila in lector_idx.items():
        if (i := por_lector.get(lector)) is not None:
            perfiles[fila] = emb[i]
    return perfiles


def build_user_content_profile(
    train: pd.DataFrame,
    lector_idx: dict[str, int],
    content_embeddings: np.ndarray,
    content_libro_idx: dict[str, int],
) -> np.ndarray:
    """Perfil de contenido por lector para `ContentUserTower`: promedio de los
    embeddings de los libros que puntuo en train (mismo `content_source` que
    la torre de item -- solo se cuentan los libros con contenido disponible
    en esa fuente). Lector sin ningun libro con contenido -> vector cero
    (equivale a "sin perfil", el modelo se apoya solo en el id_emb para el)."""
    dim = content_embeddings.shape[1]
    con_contenido = train[train["id_libro"].isin(content_libro_idx)]
    u_idx = con_contenido["id_lector"].map(lector_idx).to_numpy()
    c_idx = con_contenido["id_libro"].map(content_libro_idx).to_numpy()
    feats = content_embeddings[c_idx]

    perfiles = np.zeros((len(lector_idx), dim), dtype=np.float32)
    conteos = np.zeros(len(lector_idx), dtype=np.float64)
    np.add.at(perfiles, u_idx, feats)
    np.add.at(conteos, u_idx, 1)
    con_datos = conteos > 0
    perfiles[con_datos] /= conteos[con_datos, None]
    return perfiles.astype(np.float32)


class ColdStartDropout(layers.Layer):
    """Con probabilidad cs_drop, pone en cero el vector completo (por fila)
    solo durante entrenamiento -- ver docstring del modulo."""

    def __init__(self, cs_drop: float, **kwargs):
        super().__init__(**kwargs)
        self.cs_drop = cs_drop

    def call(self, x, training=False):
        if not training or self.cs_drop <= 0:
            return x
        mask = keras.random.uniform((keras.ops.shape(x)[0], 1)) > self.cs_drop
        return x * keras.ops.cast(mask, x.dtype)


class IDOnlyItemTower(keras.Model):
    """Torre de item SIN contenido -- solo embedding de ID, para aislar cuanto
    aporta el contenido textual vs la arquitectura Two-Tower en si (misma
    torre de usuario, mismo producto punto, pero sin la mitad de features de
    contenido). Sin `content_net` no hay forma de puntuar un libro nunca visto
    en train -- mismo techo de cold-start que CF/Neural CF (0%), a
    diferencia de `ContentItemTower`. `cs_drop` no aplica aca: no hay contenido
    de respaldo al que el modelo pueda apoyarse si se apaga el id_emb."""

    def __init__(self, num_items: int, emb_dim: int = 64, l2: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        reg = regularizers.l2(l2) if l2 > 0 else None
        self.id_emb = layers.Embedding(num_items, emb_dim, embeddings_regularizer=reg)
        self.proj = keras.Sequential([layers.Dense(emb_dim, kernel_regularizer=reg), layers.LayerNormalization()])

    def call(self, inputs, training=False):
        item_ids, _content_feats, _autor_ids = inputs
        id_vec = layers.Flatten()(self.id_emb(item_ids))
        return self.proj(id_vec)

    def get_cold_start_emb(self, content_feats, autor_ids=None):
        # Sin contenido no hay señal para libros nunca vistos en train --
        # embedding cero, mismo comportamiento que CF/Neural CF ante cold-start.
        return keras.ops.zeros((keras.ops.shape(content_feats)[0], self.id_emb.output_dim))


class ContentOnlyItemTower(keras.Model):
    """Torre de item SIN embedding de ID -- el extremo opuesto a
    `IDOnlyItemTower`, para aislar cuanto rinde el Two-Tower apoyandose
    unicamente en contenido textual (mas parecido a `content_based.py`, pero
    el MLP se entrena end-to-end contra la perdida de ranking/regresion, no
    contra similaridad coseno cruda). Al no depender del ID, no tiene
    problema de cold-start: cualquier libro con contenido se puntua igual,
    visto o no en train -- a diferencia de `ContentItemTower`, no necesita
    `cs_drop` ni un branch especial para `get_cold_start_emb`."""

    def __init__(self, content_dim: int, emb_dim: int = 64, l2: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        reg = regularizers.l2(l2) if l2 > 0 else None
        self.content_net = keras.Sequential(
            [
                layers.Dense(128, activation="gelu", kernel_regularizer=reg),
                layers.Dropout(0.1),
                layers.Dense(64, activation="gelu", kernel_regularizer=reg),
                layers.Dense(emb_dim, kernel_regularizer=reg),
            ]
        )
        self.norm = layers.LayerNormalization()

    def call(self, inputs, training=False):
        _item_ids, content_feats, _autor_ids = inputs
        return self.norm(self.content_net(content_feats, training=training))

    def get_cold_start_emb(self, content_feats, autor_ids=None):
        return self.norm(self.content_net(content_feats, training=False))


class ContentUserTower(keras.Model):
    """Torre de usuario CON contenido -- espejo de `ContentItemTower`: mitad
    embedding de ID, mitad MLP sobre el contenido agregado del historial del
    lector (promedio de los embeddings de los libros que puntuo en train,
    ver `build_user_content_profile`). Sin fallback de cold-start de lector
    -- H2/H3 miden cold-start de ITEM, no de lector (ver docstring del
    modulo), asi que un lector nunca visto en train sigue sin poder
    puntuarse, igual que con la torre de usuario simple."""

    def __init__(self, num_users: int, content_dim: int, emb_dim: int = 64, l2: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        half = emb_dim // 2
        reg = regularizers.l2(l2) if l2 > 0 else None
        self.id_emb = layers.Embedding(num_users, half, embeddings_regularizer=reg)
        self.content_net = keras.Sequential(
            [
                layers.Dense(128, activation="gelu", kernel_regularizer=reg),
                layers.Dropout(0.1),
                layers.Dense(64, activation="gelu", kernel_regularizer=reg),
                layers.Dense(half, kernel_regularizer=reg),
            ]
        )
        self.proj = keras.Sequential([layers.Dense(emb_dim, kernel_regularizer=reg), layers.LayerNormalization()])

    def call(self, inputs, training=False):
        user_ids, content_feats = inputs
        id_vec = layers.Flatten()(self.id_emb(user_ids))
        content_vec = self.content_net(content_feats, training=training)
        combined = keras.ops.concatenate([id_vec, content_vec], axis=1)
        return self.proj(combined)


class PerfilUserTower(keras.Model):
    """Torre del lector con perfiles de atributos (2026-11-08, experimento 40).

    u = id_emb(lector) + W . [perfil_autor ; perfil_editorial ; ...]

    Cada perfil es el promedio, ponderado por la nota, de los vectores de los
    valores del atributo (autores, editoriales) de los libros que el lector
    puntuo en el entrenamiento, limitado a sus `k` valores con mas peso. Es la
    version "dos torres" de lo que hace el content-based con atributos: la
    afinidad del lector con los autores que ya lee. Los vectores de los valores
    son propios de esta torre (no se comparten con la del libro).

    `perfiles`: lista de (ids (num_users, k) int32, pesos (num_users, k)
    float32, n_valores). El relleno lleva id 0 y peso 0, asi que no aporta. Un
    lector sin valores tiene perfil nulo y queda solo con su id_emb."""

    def __init__(self, num_users: int, emb_dim: int, l2: float, perfiles, perfil_dim: int = 32, **kwargs):
        super().__init__(**kwargs)
        reg = regularizers.l2(l2) if l2 > 0 else None
        self.id_emb = layers.Embedding(num_users, emb_dim, embeddings_regularizer=reg)
        self._ids = [keras.ops.convert_to_tensor(ids) for ids, _, _ in perfiles]
        self._pesos = [keras.ops.convert_to_tensor(p) for _, p, _ in perfiles]
        self.val_embs = [layers.Embedding(n, perfil_dim, embeddings_regularizer=reg) for _, _, n in perfiles]
        self.proj = layers.Dense(emb_dim, kernel_regularizer=reg, use_bias=False)

    def call(self, user_ids, training=False):
        flat = keras.ops.reshape(user_ids, (-1,))
        u = self.id_emb(flat)                                   # (batch, emb_dim)
        vecs = []
        for ids, pesos, emb in zip(self._ids, self._pesos, self.val_embs):
            fila_ids = keras.ops.take(ids, flat, axis=0)        # (batch, k)
            fila_p = keras.ops.take(pesos, flat, axis=0)        # (batch, k)
            e = emb(fila_ids)                                   # (batch, k, perfil_dim)
            vecs.append(keras.ops.sum(e * keras.ops.expand_dims(fila_p, -1), axis=1))
        perfil = keras.ops.concatenate(vecs, axis=1) if len(vecs) > 1 else vecs[0]
        return u + self.proj(perfil)


class ContentItemTower(keras.Model):
    """`cat_sizes` agrega un embedding aprendido por cada ATRIBUTO CATEGORICO
    del item (2026-09-09 autor; 2026-09-14 generalizado a varios).

    Motivacion original (autor): el autor de un libro nuevo SI se conoce, y el
    65,7% de las filas cold-start de test son de un autor que ya aparece en
    train -- señal fuerte que la torre ignoraba. Un one-hot de 21.048 autores
    seria inviable, de ahi el embedding.

    A proposito, **`cs_drop` NO los apaga**: apagar solo el id_emb y dejar
    vivos los categoricos es justo lo que le enseña al modelo a apoyarse en
    ellos cuando el item es frio. Indice 0 = valor desconocido, se fuerza a
    cero (no aporta ruido de un vector sin entrenar).

    `cat_sizes` es una lista con el cardinal (+1 por el indice 0) de cada
    columna, en el mismo orden en que vienen las columnas de `cat_ids`.
    Lista vacia = sin categoricos, equivalente a la torre pre-2026-09-09."""

    def __init__(self, num_items: int, content_dim: int, emb_dim: int = 64, cs_drop: float = 0.3, l2: float = 0.0, cat_sizes=(), cat_drop: float = 0.0, cat_dim: int | None = None, **kwargs):
        super().__init__(**kwargs)
        half = emb_dim // 2
        reg = regularizers.l2(l2) if l2 > 0 else None
        self.cat_sizes = tuple(cat_sizes)
        # cat_drop (2026-09-14): mismo mecanismo que cs_drop pero sobre los
        # categoricos. Motivacion medida: `autor` mejora +68% los libros frios
        # de autor conocido pero EMPEORA -0,047 los de autor no visto (38,7%
        # de las filas cold) -- el modelo aprende a depender del autor y el
        # indice 0 lo deja sin nada. Apagarlo a veces en entrenamiento deberia
        # forzarlo a mantener una via de respaldo por contenido. Nunca probado.
        self.cat_drop = cat_drop
        self.cat_dim = (cat_dim if cat_dim is not None else emb_dim // 4) if self.cat_sizes else 0
        self.cat_embs = [
            layers.Embedding(n, self.cat_dim, embeddings_regularizer=reg) for n in self.cat_sizes
        ]
        self.id_emb = layers.Embedding(num_items, half, embeddings_regularizer=reg)
        self.cs_dropout = ColdStartDropout(cs_drop)
        self.cat_dropout = ColdStartDropout(cat_drop)
        self.content_net = keras.Sequential(
            [
                layers.Dense(128, activation="gelu", kernel_regularizer=reg),
                layers.Dropout(0.1),
                layers.Dense(64, activation="gelu", kernel_regularizer=reg),
                layers.Dense(half, kernel_regularizer=reg),
            ]
        )
        self.proj = keras.Sequential([layers.Dense(emb_dim, kernel_regularizer=reg), layers.LayerNormalization()])

    def _cat_vec(self, cat_ids):
        """cat_ids: (batch, n_cats), una columna por atributo categorico.
        El indice 0 (valor desconocido) se fuerza a cero en cada columna."""
        vecs = []
        for j, emb in enumerate(self.cat_embs):
            col = cat_ids[:, j : j + 1]                      # (batch, 1)
            vec = layers.Flatten()(emb(col))                 # (batch, cat_dim)
            conocido = keras.ops.cast(col > 0, vec.dtype)    # (batch, 1), broadcast
            vecs.append(vec * conocido)
        return keras.ops.concatenate(vecs, axis=1) if len(vecs) > 1 else vecs[0]

    def call(self, inputs, training=False):
        item_ids, content_feats, cat_ids = inputs
        id_vec = layers.Flatten()(self.id_emb(item_ids))
        id_vec = self.cs_dropout(id_vec, training=training)
        content_vec = self.content_net(content_feats, training=training)
        bloques = [id_vec, content_vec]
        if self.cat_sizes:
            # NO pasa por cs_dropout (el del id) -- ver docstring de la clase.
            # Con cat_drop>0 tiene su propio dropout, independiente.
            bloques.append(self.cat_dropout(self._cat_vec(cat_ids), training=training))
        return self.proj(keras.ops.concatenate(bloques, axis=1))

    def get_cold_start_emb(self, content_feats, cat_ids=None):
        content_vec = self.content_net(content_feats, training=False)
        bloques = [keras.ops.zeros_like(content_vec), content_vec]
        if self.cat_sizes:
            bloques.append(self._cat_vec(cat_ids))
        return self.proj(keras.ops.concatenate(bloques, axis=1))


class TwoTower(keras.Model):
    """Objetivo "ranking": `call()` espera item_ids/content_feats LIST-WISE
    -- (batch, list_size) / (batch, list_size, content_dim), list_size =
    1 + n_negativos, columna 0 = positivo. Devuelve (batch, list_size)
    scores, uno por candidato, para `PairwiseLogisticLoss` (BPR).

    Objetivo "regression": item_ids/content_feats vienen PLANOS (batch,1) /
    (batch, content_dim) -- un solo candidato por fila, MSE contra el
    rating. `list_wise` en el constructor elige el modo."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        content_dim: int | None,
        emb_dim: int = 64,
        cs_drop: float = 0.3,
        l2: float = 0.0,
        list_wise: bool = True,
        num_hard_negatives: int | None = None,
        use_id: bool = True,
        user_content_dim: int | None = None,
        cat_sizes=(),
        cat_drop: float = 0.0,
        cat_dim: int | None = None,
        user_perfiles=None,
        perfil_dim: int = 32,
        **kwargs,
    ):
        super().__init__(**kwargs)
        reg = regularizers.l2(l2) if l2 > 0 else None
        self.list_wise = list_wise
        self.user_content_dim = user_content_dim
        self.cat_sizes = tuple(cat_sizes)
        # user_content_dim=None (default) -> torre de usuario simple, igual
        # que siempre. Si no, torre de usuario CON contenido agregado del
        # historial (ver ContentUserTower / build_user_content_profile).
        # user_perfiles (2026-11-08): torre del lector con perfiles de
        # atributos (ver PerfilUserTower). Devuelve (batch, emb_dim) a partir de
        # los ids, igual que la torre simple, asi que el resto no cambia.
        if user_content_dim is not None:
            self.user_tower = ContentUserTower(num_users, user_content_dim, emb_dim, l2)
        elif user_perfiles:
            self.user_tower = PerfilUserTower(num_users, emb_dim, l2, user_perfiles, perfil_dim)
        else:
            self.user_tower = layers.Embedding(num_users, emb_dim, embeddings_regularizer=reg)
        # content_dim=None -> sin contenido (IDOnlyItemTower). use_id=False ->
        # sin ID (ContentOnlyItemTower), el extremo opuesto. Ambos en False a
        # la vez no tiene sentido (nada que aprender) -- se valida en
        # TwoTowerRecommender antes de llegar aca.
        if content_dim is None:
            self.item_tower = IDOnlyItemTower(num_items, emb_dim, l2)
        elif not use_id:
            self.item_tower = ContentOnlyItemTower(content_dim, emb_dim, l2)
        else:
            self.item_tower = ContentItemTower(
                num_items, content_dim, emb_dim, cs_drop, l2, cat_sizes=self.cat_sizes,
                cat_drop=cat_drop, cat_dim=cat_dim,
            )
        if list_wise:
            self.loss_fn = keras_rs.losses.PairwiseLogisticLoss()
            self.hard_negative_mining = (
                keras_rs.layers.HardNegativeMining(num_hard_negatives=num_hard_negatives)
                if num_hard_negatives
                else None
            )
        else:
            self.loss_fn = keras.losses.MeanSquaredError()

    def call(self, inputs, training=False):
        # Orden fijo de inputs: user_ids, item_ids, content_feats,
        # [cat_ids si cat_sizes], [user_content_feats si user_content_dim].
        user_ids, item_ids, content_feats = inputs[0], inputs[1], inputs[2]
        i = 3
        # Sin categoricos se pasa un tensor de ceros, no None: Keras recorre
        # la estructura de inputs de la sublayer y falla con None adentro.
        cat_ids = keras.ops.expand_dims(keras.ops.zeros_like(item_ids), -1)
        if self.cat_sizes:
            cat_ids = inputs[i]
            i += 1
        n_cats = len(self.cat_sizes) or 1
        if self.user_content_dim is not None:
            u = self.user_tower((user_ids, inputs[i]), training=training)  # (batch, emb_dim)
        else:
            u = layers.Flatten()(self.user_tower(user_ids))  # (batch, emb_dim)

        if not self.list_wise:
            flat_cat = keras.ops.reshape(cat_ids, (-1, n_cats))
            v = self.item_tower((item_ids, content_feats, flat_cat), training=training)
            return keras.ops.sum(u * v, axis=1, keepdims=True)

        batch = keras.ops.shape(item_ids)[0]
        content_dim = keras.ops.shape(content_feats)[-1]
        flat_ids = keras.ops.reshape(item_ids, (-1, 1))
        flat_content = keras.ops.reshape(content_feats, (-1, content_dim))
        flat_cat = keras.ops.reshape(cat_ids, (-1, n_cats))
        flat_item_emb = self.item_tower((flat_ids, flat_content, flat_cat), training=training)
        item_embs = keras.ops.reshape(flat_item_emb, (batch, -1, keras.ops.shape(flat_item_emb)[-1]))

        u_expand = keras.ops.expand_dims(u, 1)  # (batch, 1, emb_dim)
        return keras.ops.sum(u_expand * item_embs, axis=-1)  # (batch, list_size)

    def compute_loss(self, x, y, y_pred, sample_weight, training=True):
        if not self.list_wise:
            loss = self.loss_fn(y, y_pred, sample_weight)
        else:
            scores, labels = y_pred, y
            if self.hard_negative_mining is not None:
                # muestrear un pool grande de negativos (list_size) y quedarse
                # solo con los N mas "dificiles" (score mas alto) + el positivo
                # antes de calcular la loss -- señal de gradiente mas fuerte que
                # negativos puramente al azar (keras_rs.layers.HardNegativeMining).
                scores, labels = self.hard_negative_mining(scores, labels)
            loss = self.loss_fn(labels, scores, sample_weight)
        # BUG corregido 2026-09-21: Keras suma los terminos de regularizacion
        # (el l2 de embeddings y capas densas) en el compute_loss BASE; al
        # sobrescribirlo hay que sumarlos a mano. Sin esto `l2` no tenia NINGUN
        # efecto -- verificado: pesos identicos bit a bit con l2=0 y l2=10.
        # Con l2=0 no hay terminos y nada cambia.
        if self.losses:
            loss = loss + keras.ops.sum(self.losses)
        return loss


class TwoTowerRecommender(BaseRecommender):
    def __init__(
        self,
        content_source: str | None = "resumen",
        objetivo: str = "ranking",
        emb_dim: int = 64,
        cs_drop: float = 0.3,
        epochs: int = 5,
        batch_size: int = 8192,
        n_negativos: int = 4,
        num_hard_negatives: int | None = None,
        l2: float = 0.0,
        lr_schedule: bool = False,
        learning_rate: float = 1e-3,
        warmup_epochs: float = 2.0,
        use_id: bool = True,
        use_user_content: bool = False,
        use_genero: bool = False,
        use_autor: bool = False,
        use_editorial: bool = False,
        use_sentimiento: bool = False,
        user_content_source: str = "items",
        cat_drop: float = 0.0,
        cat_dim: int | None = None,
        criticas_variant: str = "final",
        perfil_lector: tuple = (),
        perfil_k: int = 64,
        perfil_dim: int = 32,
        peso_nota: str | float | None = None,
        seed: int = 42,
    ):
        # parametros del constructor, para la clave del cache de fit (TT_CACHE_DIR)
        self._params = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        assert objetivo in ("regression", "ranking"), objetivo
        assert criticas_variant in ("final", "tune"), criticas_variant
        # perfil_lector (2026-11-08, experimento 40): atributos ("autor",
        # "editorial") con los que la torre del lector arma su perfil (ver
        # PerfilUserTower). () = torre simple, la publicada.
        self.perfil_lector = tuple(perfil_lector)
        assert set(self.perfil_lector) <= {"autor", "editorial"}, self.perfil_lector
        assert not self.perfil_lector or (objetivo == "ranking" and not use_user_content), (
            "perfil_lector solo con objetivo ranking y sin use_user_content"
        )
        self.perfil_k = perfil_k
        self.perfil_dim = perfil_dim
        # peso_nota (2026-11-08, experimento 40): peso de cada ejemplo de
        # entrenamiento segun la nota del libro leido. None = todas pesan igual
        # (lo publicado: un 1 cuenta como un 10). "lineal" = nota / nota media;
        # "cuadratico" = nota^2, normalizado a media 1; un numero p = nota^p,
        # normalizado a media 1; "umbral" = 1 si la nota es 7 o mas y 0,5 si no.
        assert peso_nota in (None, "lineal", "cuadratico", "umbral") or isinstance(peso_nota, (int, float)), peso_nota
        assert peso_nota is None or objetivo == "ranking", "peso_nota solo con objetivo ranking"
        self.peso_nota = peso_nota
        # "final" (criticas con par en train, <=2024) para evaluar sobre test;
        # "tune" (pares en train_tune, <=2022) para elegir hiperparametros con
        # validation -- ver load_content (fix de fuga temporal, 2026-09-09).
        self.criticas_variant = criticas_variant
        assert use_id or content_source is not None, (
            "use_id=False y content_source=None a la vez no tiene sentido -- "
            "la torre de item se queda sin ninguna feature."
        )
        assert not use_user_content or content_source is not None, (
            "use_user_content=True necesita content_source (el perfil de "
            "usuario se arma con la misma fuente de contenido de los items)."
        )
        assert not use_genero or content_source is not None, (
            "use_genero=True necesita content_source (el one-hot de genero "
            "se concatena al embedding de contenido, ver load_genero_onehot)."
        )
        self.content_source = content_source
        # use_id=False -> ContentOnlyItemTower (torre de item sin embedding
        # de ID, ver docstring de la clase) -- ablation complementaria a
        # content_source=None (IDOnlyItemTower).
        self.use_id = use_id
        # torre de usuario CON contenido -- perfil agregado del historial de
        # lectura (ver build_user_content_profile/ContentUserTower).
        self.use_user_content = use_user_content
        # genero como feature estructural explicita, concatenada al
        # embedding de contenido del item (ver load_genero_onehot).
        self.use_genero = use_genero
        # autor como embedding aprendido en la torre de item (ver
        # ContentItemTower) -- disponible tambien para items frios.
        self.use_autor = use_autor
        # editorial: mismo mecanismo que autor y MAS cobertura en frio (96,4% de
        # las filas cold tienen editorial vista en train, vs 65,7% del autor),
        # asi que apunta justo al segmento donde el autor no llega. 2026-09-14.
        self.use_editorial = use_editorial
        # use_sentimiento (2026-09-17): polaridad del texto de las criticas como
        # ESCALAR (+ indicador), no como embedding de 768 dims. Hipotesis
        # distinta de las seis ya probadas -- ver
        # content_based.build_sentimiento_cache. Se concatena al vector de
        # contenido igual que el one-hot de genero.
        self.use_sentimiento = use_sentimiento
        assert user_content_source in ("items", "criticas"), user_content_source
        self.user_content_source = user_content_source
        self.cat_drop = cat_drop
        self.cat_dim = cat_dim
        self.objetivo = objetivo
        self.emb_dim = emb_dim
        self.cs_drop = cs_drop
        self.epochs = epochs
        self.batch_size = batch_size
        # warmup + coseno (idea de VG_Recommender, 25_two_tower_search.py) --
        # opcional, "adam" plano (lr constante) sigue siendo el default.
        self.lr_schedule = lr_schedule
        self.learning_rate = learning_rate
        self.warmup_epochs = warmup_epochs
        # con hard negative mining, n_negativos es el TAMAÑO DEL POOL del que
        # se van a minar los `num_hard_negatives` mas dificiles -- tiene que
        # ser mayor a num_hard_negatives para que tenga sentido.
        self.n_negativos = n_negativos
        self.num_hard_negatives = num_hard_negatives
        self.l2 = l2
        self.seed = seed
        self.media_global = 0.0

    def _build_optimizer(self, n_filas: int):
        if not self.lr_schedule:
            # BUG corregido 2026-09-21: devolvia el string "adam", que usa la
            # tasa por defecto (1e-3) e IGNORABA `learning_rate`. Con el
            # default es identico; el barrido de learning_rate del experimento
            # 06 no habia probado nada.
            return keras.optimizers.Adam(learning_rate=self.learning_rate)
        pasos_por_epoca = max(1, n_filas // self.batch_size)
        warmup_steps = int(self.warmup_epochs * pasos_por_epoca)
        decay_steps = max(1, self.epochs * pasos_por_epoca - warmup_steps)
        schedule = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=0.0,
            decay_steps=decay_steps,
            warmup_target=self.learning_rate,
            warmup_steps=warmup_steps,
        )
        return keras.optimizers.Adam(learning_rate=schedule, weight_decay=1e-4)

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        # Semillas. set_random_seed fija la inicializacion de pesos y el
        # sampleo de numpy, pero el dropout de cold-start usa el generador
        # GLOBAL de Keras (global_seed_generator), que se crea una sola vez
        # por proceso y set_random_seed no reinicia: sin el reinicio, el
        # resultado de una misma semilla dependia de los modelos entrenados
        # antes en la misma ejecucion (hasta ~0.003 de NDCG@10; la hipotesis
        # vieja de este comentario, la suma no asociativa en 8 hilos, resulto
        # no ser la causa). Con el reinicio, cada fit es reproducible bit a
        # bit e independiente del orden (verificado 2026-11-08: experimentos
        # 41 y 42 dan identico en las filas que comparten).
        from keras.src.backend.common import global_state

        global_state.set_global_attribute("global_seed_generator", None)
        keras.utils.set_random_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.media_global = float(train["rating"].mean())

        # content_source=None -> ablation sin contenido (ver IDOnlyItemTower):
        # ni filtra el catalogo a libros con contenido, ni carga embeddings --
        # arquitectura idéntica salvo la mitad de contenido de la torre de
        # item, para aislar cuanto aporta el texto vs el Two-Tower en si.
        if self.content_source is None:
            self.content_embeddings, self.content_libro_idx = None, None
        else:
            self.content_embeddings, self.content_libro_idx = load_content(
                self.content_source, criticas_variant=self.criticas_variant
            )
            if self.use_genero:
                # concatena el one-hot de genero (19-dim) a cada vector de
                # contenido -- mismo indice de libros que la fuente de
                # contenido elegida, sin genero (nunca deberia pasar dentro
                # del universo, pero por las dudas) se deja en ceros.
                genero_onehot, genero_libro_idx = load_genero_onehot()
                dim_contenido = self.content_embeddings.shape[1]
                dim_genero = genero_onehot.shape[1]
                combinado = np.zeros(
                    (len(self.content_libro_idx), dim_contenido + dim_genero), dtype=np.float32
                )
                for libro, idx in self.content_libro_idx.items():
                    combinado[idx, :dim_contenido] = self.content_embeddings[idx]
                    if libro in genero_libro_idx:
                        combinado[idx, dim_contenido:] = genero_onehot[genero_libro_idx[libro]]
                self.content_embeddings = combinado

            if self.use_sentimiento:
                # mismo patron que genero: 2 columnas extra al vector de contenido
                sent, sent_idx = load_sentimiento(self.criticas_variant)
                dim_prev = self.content_embeddings.shape[1]
                combinado = np.zeros((len(self.content_libro_idx), dim_prev + 2), dtype=np.float32)
                for libro, idx in self.content_libro_idx.items():
                    combinado[idx, :dim_prev] = self.content_embeddings[idx]
                    if libro in sent_idx:
                        combinado[idx, dim_prev:] = sent[sent_idx[libro]]
                self.content_embeddings = combinado
            # Two-Tower necesita contenido para cada item -> restringido a
            # libros con contenido disponible en la fuente elegida.
            train = train[train["id_libro"].isin(self.content_libro_idx)].copy()

        clave = self._clave_cache(train)
        if clave is not None and self._cargar_cache(clave):
            return

        lectores = train["id_lector"].unique()
        libros_train = train["id_libro"].unique()
        self.lector_idx = {u: i for i, u in enumerate(lectores)}
        libro_idx_train = {b: i for i, b in enumerate(libros_train)}

        u = train["id_lector"].map(self.lector_idx).to_numpy()
        i_train = train["id_libro"].map(libro_idx_train).to_numpy()

        if self.content_source is None:
            content_dim = None
        else:
            content_idx_por_libro_train = np.array(
                [self.content_libro_idx[b] for b in libros_train]
            )
            content_dim = self.content_embeddings.shape[1]

        # Atributos categoricos del item. Indice 1..N para los valores vistos
        # en train, 0 = desconocido (ver ContentItemTower). El valor de un
        # libro frio se conoce igual, asi que esto transfiere a los items
        # nunca vistos cuya categoria si aparece en train.
        self._cat_cols = [
            c for c, activo in (("autor", self.use_autor), ("editorial", self.use_editorial)) if activo
        ]
        if self._cat_cols:
            meta = pd.read_parquet(UNIVERSO_PATH).set_index("id_libro")
            self._cat_por_libro = {c: meta[c].to_dict() for c in self._cat_cols}
            self.cat_idx = {}
            cat_sizes, columnas = [], []
            for c in self._cat_cols:
                d = self._cat_por_libro[c]
                # v == v descarta NaN (editorial tiene 25 nulos en el universo)
                vistos = sorted(
                    {v for b in libros_train if (v := d.get(b)) is not None and v == v}
                )
                self.cat_idx[c] = {v: i + 1 for i, v in enumerate(vistos)}
                cat_sizes.append(len(vistos) + 1)
                columnas.append(
                    np.array([self.cat_idx[c].get(d.get(b), 0) for b in libros_train], dtype=np.int32)
                )
            cat_idx_por_libro_train = np.stack(columnas, axis=1)  # (n_libros_train, n_cats)
        else:
            cat_sizes = []

        if self.use_user_content:
            # "items"    -> promedio del contenido de los libros que puntuo
            #               (probado 2026-09-08: negativo en las 4 metricas).
            # "criticas" -> promedio de lo que el lector ESCRIBIO (2026-09-14).
            #               Es otra señal: el resumen editorial de lo que lei
            #               no dice lo mismo que lo que yo escribi sobre eso.
            self.user_content_profile = (
                load_user_criticas_profile(self.lector_idx, self.criticas_variant)
                if self.user_content_source == "criticas"
                else build_user_content_profile(
                    train, self.lector_idx, self.content_embeddings, self.content_libro_idx
                )
            )
            user_content_dim = self.user_content_profile.shape[1]
            user_content_train = self.user_content_profile[u]
        else:
            self.user_content_profile = None
            user_content_dim = None

        if self.objetivo == "regression":
            self.model = TwoTower(
                len(lectores), len(libros_train), content_dim, self.emb_dim, self.cs_drop, self.l2,
                list_wise=False, use_id=self.use_id, user_content_dim=user_content_dim,
                cat_sizes=cat_sizes, cat_drop=self.cat_drop, cat_dim=self.cat_dim,
            )
            content_train = (
                np.zeros((len(i_train), 1), dtype=np.float32)
                if self.content_source is None
                else self.content_embeddings[content_idx_por_libro_train[i_train]]
            )
            y = train["rating"].to_numpy(dtype=np.float32)
            self.model.compile(optimizer=self._build_optimizer(len(i_train)))
            inputs = [u.reshape(-1, 1).astype(np.int32), i_train.reshape(-1, 1).astype(np.int32), content_train]
            if self._cat_cols:
                inputs.append(cat_idx_por_libro_train[i_train])  # (n, n_cats)
            if self.use_user_content:
                inputs.append(user_content_train)
            self.model.fit(
                inputs,
                y,
                epochs=self.epochs,
                batch_size=self.batch_size,
                verbose=0,
            )
        else:
            # Cada fila es una LISTA (1 positivo + n_negativos), como espera
            # keras_rs.losses.PairwiseLogisticLoss (BPR) -- ver docstring del
            # modulo. Columna 0 = positivo.
            self.model = TwoTower(
                len(lectores), len(libros_train), content_dim, self.emb_dim, self.cs_drop, self.l2,
                list_wise=True, num_hard_negatives=self.num_hard_negatives, use_id=self.use_id,
                user_content_dim=user_content_dim, cat_sizes=cat_sizes,
                cat_drop=self.cat_drop, cat_dim=self.cat_dim,
                user_perfiles=self._perfiles_lector(train, libros_train) if self.perfil_lector else None,
                perfil_dim=self.perfil_dim,
            )
            n = len(u)
            list_size = 1 + self.n_negativos
            neg_idx = rng.integers(0, len(libros_train), size=(n, self.n_negativos))
            item_ids_matrix = np.concatenate([i_train.reshape(-1, 1), neg_idx], axis=1).astype(np.int32)
            content_matrix = (
                np.zeros((n, list_size, 1), dtype=np.float32)
                if self.content_source is None
                else self.content_embeddings[content_idx_por_libro_train[item_ids_matrix]]
            )
            labels_matrix = np.zeros((n, list_size), dtype=np.float32)
            labels_matrix[:, 0] = 1.0

            self.model.compile(optimizer=self._build_optimizer(n))
            inputs = [u.reshape(-1, 1).astype(np.int32), item_ids_matrix, content_matrix]
            if self._cat_cols:
                # (n, list_size, n_cats)
                inputs.append(cat_idx_por_libro_train[item_ids_matrix])
            if self.use_user_content:
                inputs.append(user_content_train)
            pesos = None
            if self.peso_nota is not None:
                nota = train["rating"].to_numpy(dtype=np.float32)
                if self.peso_nota == "umbral":
                    pesos = np.where(nota >= 7, 1.0, 0.5).astype(np.float32)
                else:
                    expo = {"lineal": 1.0, "cuadratico": 2.0}.get(self.peso_nota, self.peso_nota)
                    pesos = nota ** expo / (nota ** expo).mean()
                # keras_rs espera un peso por elemento de la lista: el mismo en
                # toda la fila equivale a ponderar la lista entera
                pesos = np.repeat(pesos[:, None], list_size, axis=1).astype(np.float32)
            self.model.fit(
                inputs,
                labels_matrix,
                sample_weight=pesos,
                epochs=self.epochs,
                batch_size=self.batch_size,
                verbose=0,
            )

        self._libro_idx_train = libro_idx_train
        self._precompute_embeddings()
        if clave is not None:
            self._guardar_cache(clave)

    # Cache de fit (2026-11-08). Con la variable de entorno TT_CACHE_DIR, el
    # resultado de cada fit (los embeddings de lectores y libros, que es todo
    # lo que usan rank_topk y predict_rating) se guarda en disco y un fit
    # identico lo reusa en vez de reentrenar. Como el fit es reproducible bit a
    # bit (ver el reinicio del generador al principio de fit), reusar es
    # equivalente a reentrenar. La clave cubre los parametros del constructor
    # (semilla incluida), las filas de entrenamiento en orden y el contenido
    # efectivamente cargado, asi que una ablacion que modifica el contenido no
    # choca con la configuracion final. Sin la variable no cambia nada. No
    # usarlo al medir tiempos de entrenamiento (experimento 14).
    def _clave_cache(self, train: pd.DataFrame) -> str | None:
        import hashlib
        import os

        if not os.environ.get("TT_CACHE_DIR"):
            return None
        h = hashlib.sha1(b"tt-cache-v1")
        h.update(repr(sorted(self._params.items())).encode())
        filas = pd.util.hash_pandas_object(train[["id_lector", "id_libro", "rating"]], index=False)
        h.update(filas.to_numpy().tobytes())
        if self.content_embeddings is not None:
            h.update(np.ascontiguousarray(self.content_embeddings).tobytes())
            h.update(repr(list(self.content_libro_idx.items())).encode())
        return h.hexdigest()

    def _cargar_cache(self, clave: str) -> bool:
        import os

        ruta = Path(os.environ["TT_CACHE_DIR"]) / f"{clave}.npz"
        if not ruta.exists():
            return False
        z = np.load(ruta, allow_pickle=False)
        self.lector_idx = {u: i for i, u in enumerate(z["lectores"].tolist())}
        self.libro_idx = {b: i for i, b in enumerate(z["libros"].tolist())}
        self.user_embeddings = z["user_embeddings"]
        self.item_embeddings = z["item_embeddings"]
        self.media_global = float(z["media_global"])
        self.desde_cache = True
        return True

    def _guardar_cache(self, clave: str) -> None:
        import os

        carpeta = Path(os.environ["TT_CACHE_DIR"])
        carpeta.mkdir(parents=True, exist_ok=True)
        tmp = carpeta / f"{clave}.tmp.npz"
        np.savez(tmp, lectores=np.array(list(self.lector_idx)), libros=np.array(list(self.libro_idx)),
                 user_embeddings=self.user_embeddings, item_embeddings=self.item_embeddings,
                 media_global=np.float64(self.media_global))
        os.replace(tmp, carpeta / f"{clave}.npz")
        self.desde_cache = False

    def _perfiles_lector(self, train: pd.DataFrame, libros_train) -> list:
        """Para cada atributo de `perfil_lector`: por lector, sus `perfil_k`
        valores con mayor suma de notas y el peso de cada uno (la suma de notas,
        normalizada a 1 dentro del lector). Indices 1..N para los valores vistos
        en train, en el orden de `self.lector_idx`."""
        meta = pd.read_parquet(UNIVERSO_PATH).set_index("id_libro")
        en_train = set(libros_train)
        perfiles = []
        for c in self.perfil_lector:
            valores = meta[c]
            vistos = sorted({v for b, v in valores.items() if b in en_train and v is not None and v == v})
            vidx = {v: i + 1 for i, v in enumerate(vistos)}
            t = train.assign(v=train["id_libro"].map(valores).map(vidx)).dropna(subset=["v"])
            suma = t.groupby(["id_lector", "v"])["rating"].sum()
            ids = np.zeros((len(self.lector_idx), self.perfil_k), dtype=np.int32)
            pesos = np.zeros((len(self.lector_idx), self.perfil_k), dtype=np.float32)
            for lector, g in suma.groupby(level=0):
                top = g.nlargest(self.perfil_k)
                fila = self.lector_idx[lector]
                ids[fila, : len(top)] = top.index.get_level_values(1).astype(np.int32)
                pesos[fila, : len(top)] = top.to_numpy() / top.to_numpy().sum()
            perfiles.append((ids, pesos, len(vistos) + 1))
        return perfiles

    def _precompute_embeddings(self) -> None:
        """Embeddings de TODOS los libros con contenido (train + cold-start),
        y de todos los lectores vistos en train. Sin contenido
        (`content_source=None`) no hay forma de puntuar libros no vistos en
        train -- el catalogo se limita a `libros_train`, mismo techo de
        cold-start que CF/Neural CF."""
        if self.content_source is None:
            todos = list(self._libro_idx_train.keys())
            content_feats = np.zeros((len(todos), 1), dtype=np.float32)
        else:
            todos = list(self.content_libro_idx.keys())
            content_idxs = np.array([self.content_libro_idx[b] for b in todos])
            content_feats = self.content_embeddings[content_idxs]

        es_warm = np.array([b in self._libro_idx_train for b in todos])
        embs = np.zeros((len(todos), self.emb_dim), dtype=np.float32)

        # Los categoricos SI se conocen para un libro frio -- es justo el
        # punto: un item nunca visto cuyo autor/editorial esta en train hereda
        # su embedding (65,7% / 96,4% de las filas cold-start, ver resultados.md).
        if self._cat_cols:
            autores = np.stack(
                [
                    np.array(
                        [self.cat_idx[c].get(self._cat_por_libro[c].get(b), 0) for b in todos],
                        dtype=np.int32,
                    )
                    for c in self._cat_cols
                ],
                axis=1,
            )
        else:
            autores = np.zeros((len(todos), 1), dtype=np.int32)

        idx_warm = np.where(es_warm)[0]
        if len(idx_warm) > 0:
            ids_warm = np.array(
                [[self._libro_idx_train[todos[j]]] for j in idx_warm], dtype=np.int32
            )
            salida = self.model.item_tower(
                (ids_warm, content_feats[idx_warm], autores[idx_warm]), training=False
            )
            embs[idx_warm] = keras.ops.convert_to_numpy(salida)

        idx_cold = np.where(~es_warm)[0]
        if len(idx_cold) > 0:
            salida_cold = self.model.item_tower.get_cold_start_emb(
                content_feats[idx_cold], autores[idx_cold]
            )
            embs[idx_cold] = keras.ops.convert_to_numpy(salida_cold)

        self.item_embeddings = embs
        self.libro_idx = {b: i for i, b in enumerate(todos)}

        ids_lectores = np.arange(len(self.lector_idx)).reshape(-1, 1).astype(np.int32)
        if self.use_user_content:
            user_embs = self.model.user_tower(
                (ids_lectores, self.user_content_profile), training=False
            )
        else:
            user_embs = layers.Flatten()(self.model.user_tower(ids_lectores))
        self.user_embeddings = keras.ops.convert_to_numpy(user_embs)

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        """Bajo objetivo="ranking" esto es un producto punto sin calibrar
        (logit), no un rating 1-10 -- mismo caveat que neural_cf.py. Solo
        comparable en RMSE/MAE contra otros modelos si objetivo="regression"."""
        if id_lector not in self.lector_idx or id_libro not in self.libro_idx:
            return self.media_global
        u = self.user_embeddings[self.lector_idx[id_lector]]
        v = self.item_embeddings[self.libro_idx[id_libro]]
        pred = float(u @ v)
        if self.objetivo == "regression":
            return float(np.clip(pred, 1.0, 10.0))
        return pred

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        if id_lector not in self.lector_idx:
            return candidatos[:k]

        validos = [c for c in candidatos if c in self.libro_idx]
        if not validos:
            return candidatos[:k]

        u = self.user_embeddings[self.lector_idx[id_lector]]
        idxs = [self.libro_idx[c] for c in validos]
        scores = self.item_embeddings[idxs] @ u

        orden = np.argsort(scores)[::-1]
        ranking = [validos[j] for j in orden]
        faltantes = [c for c in candidatos if c not in self.libro_idx]
        return (ranking + faltantes)[:k]
