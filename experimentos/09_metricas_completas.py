"""Tabla de metricas COMPLETA para los 9 modelos (2026-09-14).

Pedido de Matt: "quiero todas las metricas posibles". Hasta ahora la tabla
maestra reportaba 5 (RMSE, NDCG@10, Recall@10, hit cold, hit warm) y las
beyond-accuracy vivian en un script suelto que nunca quedo guardado -- los
numeros estaban en resultados.md pero el codigo no, asi que no eran
reproducibles. Este script las deja todas en un solo lugar.

DOS PROTOCOLOS, porque miden cosas distintas y no son intercambiables:

  A) SAMPLEADO (100 negativos) -- precision de ranking y de rating.
     RMSE, MAE (+ segmentados cold/warm) y, para k en {5, 10, 20}:
     NDCG@k, Recall@k, Precision@k, HitRate@k, MAP@k, mas MRR.

  B) CATALOGO COMPLETO (48.868 items, sin negativos sampleados) -- es el
     unico protocolo donde las beyond-accuracy tienen sentido: con 100
     negativos la cobertura queda acotada artificialmente por construccion.
     NDCG@10 y Recall@10 (que bajo este protocolo dan la inversion de H1),
     cobertura de catalogo, Gini, novedad, diversidad intra-lista y
     serendipia.

La serendipia (Ge, Delgado-Battenfeld & Jannach, RecSys 2010) necesita un
modelo PRIMITIVO como referencia de "lo esperable": se usa Popularidad, que es
lo que el usuario encuentra sin sistema. Se calcula una sola vez y se reusa
para todos los modelos.

Uso:
    python -u experimentos/09_metricas_completas.py                 # todo
    python -u experimentos/09_metricas_completas.py --protocolo A   # solo sampleado
    python -u experimentos/09_metricas_completas.py --seeds 1       # mas rapido
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import MODELOS_TABLA_MAESTRA, cargar_datos, crear_modelo, dir_resultados
from src.evaluation.evaluator import evaluate
from src.evaluation.metrics import (
    cobertura_catalogo,
    diversidad_intra_lista,
    gini,
    ndcg_at_k,
    novedad,
    recall_at_k,
    serendipia,
)
from src.models.two_tower import load_content

KS = [5, 10, 20]
K_FULL = 10
SALIDA = dir_resultados()
# --modelos (2026-09-21): corre solo esas filas y escribe *_parcial.csv, que
# 22_fusionar_parciales.py fusiona en la tabla completa. Nunca pisa la completa.
SOLO: list[str] | None = None


def _modelos() -> list[str]:
    return [c for c in MODELOS_TABLA_MAESTRA if not SOLO or c in SOLO]


def _csv(base: str) -> str:
    return f"{base}_parcial.csv" if SOLO else f"{base}.csv"

ETIQUETAS = {
    "aleatorio": "Aleatorio",
    "user_knn": "User-kNN",
    "baseline_only": "BaselineOnly",
    "pmf": "PMF",
    "nmf": "NMF",
    "svd": "SVD",
    "bpr_mf": "BPR-MF",
    "ease": "EASE",
    "popularity": "Popularidad",
    "content_based": "Content-based",
    "item_knn": "Item-kNN",
    "cf_classic": "CF clasico",
    "neural_cf_regression": "Neural CF (reg)",
    "neural_cf_ranking": "Neural CF (rank)",
    "two_tower_regression": "Two-Tower (reg)",
    "two_tower": "Two-Tower (rank)",
    "router": "ROUTER",
}
# Deterministicos: no tiene sentido re-fitearlos por seed, solo varia el
# evaluador (mismo criterio que 01_tabla_maestra.py).
SIN_SEED = {"popularity", "content_based", "item_knn", "aleatorio", "user_knn",
            "baseline_only", "ease"}


def protocolo_a(train, test, universo, seeds):
    """Sampleado: todo lo que mide precision de ranking y de rating."""
    print("\n" + "=" * 78)
    print("PROTOCOLO A -- 100 negativos sampleados, k en " + str(KS) + "\n", flush=True)
    filas = []
    for clave in _modelos():
        t0 = time.time()
        acumulado = []
        modelo = None
        for seed in seeds:
            if clave not in SIN_SEED or modelo is None:
                modelo = crear_modelo(clave, seed=seed)
                modelo.fit(train)
            fila = {}
            for k in KS:
                r = evaluate(modelo, test, universo, train=train, seed=seed, k=k)
                for m, v in r.items():
                    if not m.startswith("_"):
                        fila[m] = v
            acumulado.append(fila)
        d = pd.DataFrame(acumulado)
        fila = {"modelo": ETIQUETAS[clave], "clave": clave, "seeds": len(seeds)}
        for m in d.columns:
            fila[m] = d[m].mean()
            fila[m + "_sd"] = d[m].std()
        filas.append(fila)
        print(
            "  {:18s} ndcg@10={:.4f} map@10={:.4f} mrr={:.4f} prec@10={:.4f} "
            "rmse={:.4f}  ({:.0f}s)".format(
                ETIQUETAS[clave],
                fila.get("ndcg@10", np.nan),
                fila.get("map@10", np.nan),
                fila.get("mrr", np.nan),
                fila.get("precision@10", np.nan),
                fila.get("rmse", np.nan),
                time.time() - t0,
            ),
            flush=True,
        )
        pd.DataFrame(filas).to_csv(SALIDA / _csv("metricas_completas_sampleado"), index=False)
    return pd.DataFrame(filas)


def top_k_full(modelo, usuarios, universo_arr, historial, k):
    """Top-k sobre el CATALOGO COMPLETO, excluyendo lo que el lector ya puntuo
    en train (practica estandar: no se recomienda lo ya leido)."""
    salida = {}
    for i, lector in enumerate(usuarios):
        ya = historial.get(lector, set())
        candidatos = [b for b in universo_arr if b not in ya] if ya else list(universo_arr)
        salida[lector] = modelo.rank_topk(lector, candidatos, k)
        if (i + 1) % 200 == 0:
            print("      {}/{} usuarios".format(i + 1, len(usuarios)), flush=True)
    return salida


def protocolo_b(train, test, universo, seed):
    """Catalogo completo: beyond-accuracy + el NDCG que invierte H1."""
    print("\n" + "=" * 78)
    print(
        "PROTOCOLO B -- catalogo completo ({:,} items), k={}, seed {}\n".format(
            len(universo), K_FULL, seed
        ),
        flush=True,
    )
    usuarios = sorted(test["id_lector"].unique())
    historial = train.groupby("id_lector")["id_libro"].apply(set).to_dict()
    universo_arr = list(universo)
    popularidad = train.groupby("id_libro").size().to_dict()
    n_inter = len(train)
    relevantes = test.groupby("id_lector")["id_libro"].apply(set).to_dict()
    rel_rating = {
        lector: dict(zip(g["id_libro"], g["rating"])) for lector, g in test.groupby("id_lector")
    }
    emb, emb_idx = load_content("resumen")
    print(
        "  {} usuarios de test, embeddings de contenido: {}".format(len(usuarios), emb.shape),
        flush=True,
    )

    # Modelo primitivo para la serendipia: Popularidad es lo que el usuario
    # encontraria solo. Se calcula una vez y se reusa para todos los modelos.
    print("  [primitivo] Popularidad, para la serendipia...", flush=True)
    primitivo = crear_modelo("popularity", seed=seed)
    primitivo.fit(train)
    rec_primitivo = top_k_full(primitivo, usuarios, universo_arr, historial, K_FULL)

    filas = []
    for clave in _modelos():
        t0 = time.time()
        print("  [{}]".format(ETIQUETAS[clave]), flush=True)
        modelo = crear_modelo(clave, seed=seed)
        modelo.fit(train)
        rec = top_k_full(modelo, usuarios, universo_arr, historial, K_FULL)

        ndcgs = [ndcg_at_k(rel_rating[u], rec[u], K_FULL) for u in usuarios]
        recalls = [recall_at_k(relevantes[u], rec[u], K_FULL) for u in usuarios]
        fila = {
            "modelo": ETIQUETAS[clave],
            "clave": clave,
            "ndcg@{}_full".format(K_FULL): float(np.mean(ndcgs)),
            "recall@{}_full".format(K_FULL): float(np.mean(recalls)),
            "cobertura": cobertura_catalogo(rec, len(universo_arr)),
            "gini": gini(rec, len(universo_arr)),
            "novedad": novedad(rec, popularidad, n_inter),
            "diversidad": diversidad_intra_lista(rec, emb, emb_idx),
            "serendipia": serendipia(rec, rec_primitivo, relevantes, K_FULL),
        }
        filas.append(fila)
        print(
            "    ndcg={:.4f} cob={:.4%} gini={:.4f} nov={:.2f} div={:.4f} "
            "seren={:.4f}  ({:.0f}s)".format(
                fila["ndcg@{}_full".format(K_FULL)],
                fila["cobertura"],
                fila["gini"],
                fila["novedad"],
                fila["diversidad"],
                fila["serendipia"],
                time.time() - t0,
            ),
            flush=True,
        )
        pd.DataFrame(filas).to_csv(SALIDA / _csv("metricas_completas_full"), index=False)
    return pd.DataFrame(filas)


def main(protocolo: str, n_seeds: int) -> None:
    train, test, universo = cargar_datos(split="test", comun=True)
    print(
        "PROTOCOLO COMUN -- train={:,} test={:,} universo={:,}".format(
            len(train), len(test), len(universo)
        ),
        flush=True,
    )
    SALIDA.mkdir(exist_ok=True)
    seeds = [42, 1, 2, 3, 4][:n_seeds]

    if protocolo in ("A", "AB"):
        a = protocolo_a(train, test, universo, seeds)
        cols = ["modelo"] + [
            c
            for c in a.columns
            if not c.endswith("_sd") and c not in ("modelo", "clave", "seeds")
        ]
        print("\n--- PROTOCOLO A ---")
        print(a[cols].round(4).to_string(index=False))
    if protocolo in ("B", "AB"):
        b = protocolo_b(train, test, universo, seeds[0])
        print("\n--- PROTOCOLO B ---")
        print(b.drop(columns=["clave"]).round(4).to_string(index=False))
    print("\nGuardado en " + str(SALIDA) + "/metricas_completas_*.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocolo", default="AB", choices=["A", "B", "AB"])
    # 5 seeds por default (2026-09-15): asi el protocolo A REEMPLAZA a la
    # tabla maestra en vez de convivir con ella con otro numero de seeds,
    # que era lo que hacia parecer que habia tres tablas distintas.
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--modelos", nargs="+", choices=MODELOS_TABLA_MAESTRA,
                    help="correr solo estas filas (escribe *_parcial.csv)")
    args = ap.parse_args()
    SOLO = args.modelos
    main(args.protocolo, args.seeds)
