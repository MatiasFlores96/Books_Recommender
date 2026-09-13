"""Neural CF (He et al. 2017) -- reemplaza el producto punto fijo de CF
clasico por una red que aprende la funcion de interaccion usuario-item.
Sigue siendo puramente colaborativo (solo IDs, sin `resumen`/genero) -- no
resuelve cold-start mejor que CF clasico, la ganancia buscada es capturar
interacciones no lineales que un producto punto no puede.

Dos variantes de entrenamiento sobre la MISMA arquitectura (plan, seccion
6.1 -- "¿importa mas el objetivo de entrenamiento que la arquitectura?"):
- "regression": salida lineal, MSE contra el rating real (1-10).
- "ranking": salida como logit, negative sampling + binary cross-entropy
  (el objetivo original del paper NCF), mismo patron que el Two-Tower de
  VG_Recommender.

Stack: Keras 3, backend torch (decision con Matt, 2026-09-06 -- el plan
mencionaba JAX/Keras, no hay razon tecnica para jax en esta maquina, CPU sin
GPU/TPU. El codigo Keras es identico sea cual sea el backend).
"""

import keras
import numpy as np
import pandas as pd
from keras import layers, regularizers

from src.models.base import BaseRecommender


def _build_ncf(
    num_users: int,
    num_items: int,
    emb_dim_mf: int = 16,
    emb_dim_mlp: int = 32,
    mlp_layers: tuple[int, ...] = (64, 32, 16),
    l2: float = 0.0,
) -> keras.Model:
    """El valor de `l2` NO es intercambiable entre objetivos -- MSE (regression)
    y BCE con negative sampling (ranking) tienen escalas de loss muy distintas.
    Tuning con `train_tune`/`validation` (2026-09-08, ver resultados.md): para
    "regression" sin regularizar la red sobreajusta rapido, tablas de
    embeddings grandes -- ~10k lectores, ~48k libros -- relativo al volumen de
    interacciones por entidad; l2=0.01+epochs=20 es el mejor punto encontrado
    (mas epochs a partir de ahi empeora, ya sobreajusta de nuevo). Para
    "ranking" ese mismo l2 rompe el modelo (NDCG cae de 0.52 a 0.05, peor que
    el azar) -- se dejo en 0.0; ahi mas epochs tampoco ayuda (NDCG cae de
    0.67 en epochs=5 a 0.65 en epochs=15/20), asi que "ranking" se queda en
    epochs=5 por defecto. Cada objetivo trae su propio l2/epochs en el yaml de
    config, no hay un default compartido razonable."""
    reg = regularizers.l2(l2)
    user_input = keras.Input(shape=(1,), dtype="int32", name="user")
    item_input = keras.Input(shape=(1,), dtype="int32", name="item")

    user_emb_gmf = layers.Flatten()(
        layers.Embedding(num_users, emb_dim_mf, embeddings_regularizer=reg)(user_input)
    )
    item_emb_gmf = layers.Flatten()(
        layers.Embedding(num_items, emb_dim_mf, embeddings_regularizer=reg)(item_input)
    )
    gmf = layers.Multiply()([user_emb_gmf, item_emb_gmf])

    user_emb_mlp = layers.Flatten()(
        layers.Embedding(num_users, emb_dim_mlp, embeddings_regularizer=reg)(user_input)
    )
    item_emb_mlp = layers.Flatten()(
        layers.Embedding(num_items, emb_dim_mlp, embeddings_regularizer=reg)(item_input)
    )
    mlp = layers.Concatenate()([user_emb_mlp, item_emb_mlp])
    for units in mlp_layers:
        mlp = layers.Dense(units, activation="relu", kernel_regularizer=reg)(mlp)

    combinado = layers.Concatenate()([gmf, mlp])
    salida = layers.Dense(1, name="salida")(combinado)
    return keras.Model(inputs=[user_input, item_input], outputs=salida)


class NeuralCFRecommender(BaseRecommender):
    def __init__(
        self,
        objetivo: str = "ranking",
        epochs: int = 5,
        batch_size: int = 8192,
        n_negativos: int = 4,
        l2: float = 0.0,
        seed: int = 42,
    ):
        assert objetivo in ("regression", "ranking"), objetivo
        self.objetivo = objetivo
        self.epochs = epochs
        self.batch_size = batch_size
        self.n_negativos = n_negativos
        self.l2 = l2
        self.seed = seed
        self.media_global = 0.0
        self.lector_idx: dict[str, int] = {}
        self.libro_idx: dict[str, int] = {}

    def fit(self, train: pd.DataFrame, config: dict | None = None) -> None:
        # 2026-09-09: sin esto solo se seedeaba el muestreo de negativos
        # (numpy), no la inicializacion de pesos de Keras/torch -- dos corridas
        # con el mismo seed no daban lo mismo (mismo bug ya corregido en
        # two_tower.py el 2026-09-07, detectado aca en la revision critica).
        keras.utils.set_random_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.media_global = float(train["rating"].mean())

        lectores = train["id_lector"].unique()
        libros = train["id_libro"].unique()
        self.lector_idx = {u: i for i, u in enumerate(lectores)}
        self.libro_idx = {b: i for i, b in enumerate(libros)}
        n_users, n_items = len(lectores), len(libros)

        u = train["id_lector"].map(self.lector_idx).to_numpy()
        i = train["id_libro"].map(self.libro_idx).to_numpy()

        self.model = _build_ncf(n_users, n_items, l2=self.l2)

        if self.objetivo == "regression":
            self.model.compile(optimizer="adam", loss="mse")
            y = train["rating"].to_numpy(dtype=np.float32)
            self.model.fit([u, i], y, epochs=self.epochs, batch_size=self.batch_size, verbose=0)
        else:
            neg_items = rng.integers(0, n_items, size=len(u) * self.n_negativos)
            u_neg = np.repeat(u, self.n_negativos)
            u_all = np.concatenate([u, u_neg])
            i_all = np.concatenate([i, neg_items])
            y_all = np.concatenate(
                [np.ones(len(u)), np.zeros(len(neg_items))]
            ).astype(np.float32)

            self.model.compile(
                optimizer="adam", loss=keras.losses.BinaryCrossentropy(from_logits=True)
            )
            self.model.fit(
                [u_all, i_all], y_all, epochs=self.epochs, batch_size=self.batch_size, verbose=0
            )

    def predict_rating(self, id_lector: str, id_libro: str) -> float:
        """Bajo objetivo="ranking" esto devuelve un logit, no un rating
        calibrado 1-10 -- BaseRecommender exige el metodo igual, pero para
        RMSE/MAE usar la variante entrenada con objetivo="regression"."""
        if id_lector not in self.lector_idx or id_libro not in self.libro_idx:
            return self.media_global
        u = np.array([[self.lector_idx[id_lector]]])
        i = np.array([[self.libro_idx[id_libro]]])
        return float(self.model.predict_on_batch([u, i])[0, 0])

    def rank_topk(self, id_lector: str, candidatos: list[str], k: int) -> list[str]:
        if id_lector not in self.lector_idx:
            return candidatos[:k]

        validos = [c for c in candidatos if c in self.libro_idx]
        if not validos:
            return candidatos[:k]

        u_idx = self.lector_idx[id_lector]
        u_arr = np.full((len(validos), 1), u_idx, dtype=np.int32)
        i_arr = np.array([[self.libro_idx[c]] for c in validos], dtype=np.int32)
        scores = np.asarray(self.model.predict_on_batch([u_arr, i_arr])).flatten()

        orden = np.argsort(scores)[::-1]
        ranking = [validos[j] for j in orden]
        faltantes = [c for c in candidatos if c not in self.libro_idx]
        return (ranking + faltantes)[:k]
