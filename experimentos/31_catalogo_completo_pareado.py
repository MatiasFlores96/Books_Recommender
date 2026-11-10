"""Catalogo completo: significancia de los mejores modelos entre si (seccion 4.8
de la tesis; 2026-10-13).

El experimento 10 compara en catalogo completo solo ALS, el Two-Tower y el
hibrido conmutado. Pero en ese protocolo el NDCG@10 mas alto lo obtiene BPR-MF
(metricas_completas_full.csv, una semilla), seguido de cerca por el hibrido y
EASE. Antes de escribirlo hay que saber si esas diferencias son distinguibles
del ruido: aca se calculan el NDCG@10 y el Recall@10 por lector de los cinco
modelos y el test de Wilcoxon por lector entre cada par.

Para explicar el cambio de orden respecto del protocolo de negativos
muestreados, se mide tambien, en catalogo completo, el acierto en libros sin y
con historial (misma definicion que el evaluador: fraccion de las interacciones
de test cuyo libro aparece entre los diez primeros del lector) y la proporcion
de libros sin historial dentro de las listas.

Misma construccion que el experimento 10 (semilla 42, k=10, candidatos = todo
el universo menos lo que el lector ya puntuo en train).

Uso:  python -u experimentos/31_catalogo_completo_pareado.py   (~20 min)
Salida: resultados/catalogo_completo_pareado.csv     (un par de modelos por fila)
        resultados/catalogo_completo_por_modelo.csv  (media por modelo)
        resultados/catalogo_completo_por_lector.npz  (NDCG@10 y Recall@10 por lector)
"""

import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config_final import cargar_datos, crear_modelo, dir_resultados, crear_hibrido
from src.evaluation.metrics import ndcg_at_k, recall_at_k

SEED = 42
K = 10


def top_k_full(modelo, usuarios, catalogo, historial, k):
    salida = {}
    for lector in usuarios:
        ya = historial.get(lector, set())
        cand = [b for b in catalogo if b not in ya] if ya else list(catalogo)
        salida[lector] = modelo.rank_topk(lector, cand, k)
    return salida


def main():
    train, test, universo = cargar_datos(split="test", comun=True)
    usuarios = sorted(test["id_lector"].unique())
    historial = train.groupby("id_lector")["id_libro"].apply(set).to_dict()
    relevantes = test.groupby("id_lector")["id_libro"].apply(set).to_dict()
    rel_rating = {l: dict(zip(g["id_libro"], g["rating"])) for l, g in test.groupby("id_lector")}
    catalogo = list(universo)
    train_libros = set(train["id_libro"])

    # --sumar content_based (2026-11-06): agrega el content-based de la config
    # final (con autor, editorial y genero) a las salidas existentes, sin
    # re-entrenar los otros cinco modelos. Asi sus numeros quedan exactamente
    # como estaban (BPR-MF varia entre corridas por los hilos de `implicit`).
    if "--sumar" in sys.argv:
        sumar(train, test, universo, usuarios, historial, relevantes, rel_rating, catalogo, train_libros)
        return
    # --actualizar (2026-11-08): recalcula solo el Two-Tower y el hibrido con la
    # config final vigente y reusa las salidas de los demas modelos, por el
    # mismo motivo que --sumar (ALS, EASE y el content-based son
    # deterministicos; BPR-MF no). Rehace todos los pares.
    if "--actualizar" in sys.argv:
        actualizar(train, usuarios, historial, relevantes, rel_rating, catalogo, train_libros)
        return

    cf = crear_modelo("cf_classic", seed=SEED)
    cf.fit(train)
    tt = crear_modelo("two_tower", seed=SEED)
    tt.fit(train)
    ro = crear_hibrido(cf, tt, seed=SEED)
    ro.fit(train)
    bpr = crear_modelo("bpr_mf", seed=SEED)
    bpr.fit(train)
    ease = crear_modelo("ease", seed=SEED)
    ease.fit(train)
    modelos = {"ALS": cf, "Two-Tower": tt, "Híbrido conmutado": ro, "BPR-MF": bpr, "EASE": ease}

    nd, rc, filas_m = {}, {}, []
    for nombre, modelo in modelos.items():
        t0 = time.time()
        rec = top_k_full(modelo, usuarios, catalogo, historial, K)
        nd[nombre] = np.array([ndcg_at_k(rel_rating[u], rec[u], K) for u in usuarios])
        rc[nombre] = np.array([recall_at_k(relevantes[u], rec[u], K) for u in usuarios])
        frio, calido = [], []
        for u in usuarios:
            top = set(rec[u][:K])
            for libro in relevantes[u]:
                (frio if libro not in train_libros else calido).append(libro in top)
        nuevos = np.mean([np.mean([b not in train_libros for b in rec[u][:K]]) for u in usuarios])
        filas_m.append({"modelo": nombre, "ndcg@10_full": nd[nombre].mean(), "recall@10_full": rc[nombre].mean(),
                        "hit@10_frio_full": np.mean(frio), "hit@10_calido_full": np.mean(calido),
                        "proporcion_sin_historial_en_listas": nuevos})
        print(f"  {nombre:20s} ndcg={nd[nombre].mean():.4f} recall={rc[nombre].mean():.4f} "
              f"frio={np.mean(frio):.4f} calido={np.mean(calido):.4f} nuevos={nuevos:.3f} ({time.time() - t0:.0f}s)", flush=True)

    filas = []
    for a, b in itertools.combinations(modelos, 2):
        filas.append({"a": a, "b": b,
                      "ndcg_dif": nd[a].mean() - nd[b].mean(), "p_ndcg": float(wilcoxon(nd[a], nd[b]).pvalue),
                      "recall_dif": rc[a].mean() - rc[b].mean(), "p_recall": float(wilcoxon(rc[a], rc[b]).pvalue)})
    d = pd.DataFrame(filas)
    print("\n" + d.round(4).to_string(index=False))
    pd.DataFrame(filas_m).to_csv(dir_resultados() / "catalogo_completo_por_modelo.csv", index=False)
    d.to_csv(dir_resultados() / "catalogo_completo_pareado.csv", index=False)
    np.savez(dir_resultados() / "catalogo_completo_por_lector.npz", usuarios=np.array(usuarios),
             **{f"ndcg_{n}": v for n, v in nd.items()}, **{f"recall_{n}": v for n, v in rc.items()})


def actualizar(train, usuarios, historial, relevantes, rel_rating, catalogo, train_libros):
    cf = crear_modelo("cf_classic", seed=SEED)
    cf.fit(train)
    tt = crear_modelo("two_tower", seed=SEED)
    tt.fit(train)
    ro = crear_hibrido(cf, tt, seed=SEED)
    ro.fit(train)
    ruta_npz = dir_resultados() / "catalogo_completo_por_lector.npz"
    previo = dict(np.load(ruta_npz, allow_pickle=True))
    assert list(previo["usuarios"]) == list(usuarios), "los lectores no coinciden con la corrida previa"
    m = pd.read_csv(dir_resultados() / "catalogo_completo_por_modelo.csv")
    for nombre, modelo in {"Two-Tower": tt, "Híbrido conmutado": ro}.items():
        t0 = time.time()
        rec = top_k_full(modelo, usuarios, catalogo, historial, K)
        nd = np.array([ndcg_at_k(rel_rating[u], rec[u], K) for u in usuarios])
        rc = np.array([recall_at_k(relevantes[u], rec[u], K) for u in usuarios])
        frio, calido = [], []
        for u in usuarios:
            top = set(rec[u][:K])
            for libro in relevantes[u]:
                (frio if libro not in train_libros else calido).append(libro in top)
        nuevos = np.mean([np.mean([b not in train_libros for b in rec[u][:K]]) for u in usuarios])
        fila = {"ndcg@10_full": nd.mean(), "recall@10_full": rc.mean(), "hit@10_frio_full": np.mean(frio),
                "hit@10_calido_full": np.mean(calido), "proporcion_sin_historial_en_listas": nuevos}
        i = m.index[m["modelo"] == nombre]
        assert len(i) == 1, nombre
        for c, v in fila.items():
            m.loc[i[0], c] = v
        previo[f"ndcg_{nombre}"], previo[f"recall_{nombre}"] = nd, rc
        print(f"  {nombre:20s} ndcg={nd.mean():.4f} recall={rc.mean():.4f} frio={np.mean(frio):.4f} "
              f"calido={np.mean(calido):.4f} nuevos={nuevos:.3f} ({time.time() - t0:.0f}s)", flush=True)
    filas = []
    # mismos pares, en el mismo orden y sentido que la salida previa
    previos = pd.read_csv(dir_resultados() / "catalogo_completo_pareado.csv")
    for a, b in zip(previos["a"], previos["b"]):
        na, nb, ra, rb = previo[f"ndcg_{a}"], previo[f"ndcg_{b}"], previo[f"recall_{a}"], previo[f"recall_{b}"]
        filas.append({"a": a, "b": b, "ndcg_dif": na.mean() - nb.mean(), "p_ndcg": float(wilcoxon(na, nb).pvalue),
                      "recall_dif": ra.mean() - rb.mean(), "p_recall": float(wilcoxon(ra, rb).pvalue)})
    d = pd.DataFrame(filas)
    print()
    print(d.round(4).to_string(index=False))
    m.to_csv(dir_resultados() / "catalogo_completo_por_modelo.csv", index=False)
    d.to_csv(dir_resultados() / "catalogo_completo_pareado.csv", index=False)
    np.savez(ruta_npz, **previo)


def sumar(train, test, universo, usuarios, historial, relevantes, rel_rating, catalogo, train_libros):
    nombre = "Content-based"
    cb = crear_modelo("content_based")
    cb.fit(train)
    t0 = time.time()
    rec = top_k_full(cb, usuarios, catalogo, historial, K)
    nd = np.array([ndcg_at_k(rel_rating[u], rec[u], K) for u in usuarios])
    rc = np.array([recall_at_k(relevantes[u], rec[u], K) for u in usuarios])
    frio, calido = [], []
    for u in usuarios:
        top = set(rec[u][:K])
        for libro in relevantes[u]:
            (frio if libro not in train_libros else calido).append(libro in top)
    nuevos = np.mean([np.mean([b not in train_libros for b in rec[u][:K]]) for u in usuarios])
    print(f"  {nombre:20s} ndcg={nd.mean():.4f} recall={rc.mean():.4f} frio={np.mean(frio):.4f} "
          f"calido={np.mean(calido):.4f} nuevos={nuevos:.3f} ({time.time() - t0:.0f}s)", flush=True)

    ruta_npz = dir_resultados() / "catalogo_completo_por_lector.npz"
    previo = dict(np.load(ruta_npz, allow_pickle=True))
    assert list(previo["usuarios"]) == list(usuarios), "los lectores no coinciden con la corrida previa"
    otros = [k[len("ndcg_"):] for k in previo if k.startswith("ndcg_") and k != f"ndcg_{nombre}"]
    filas = [{"a": a, "b": nombre,
              "ndcg_dif": previo[f"ndcg_{a}"].mean() - nd.mean(),
              "p_ndcg": float(wilcoxon(previo[f"ndcg_{a}"], nd).pvalue),
              "recall_dif": previo[f"recall_{a}"].mean() - rc.mean(),
              "p_recall": float(wilcoxon(previo[f"recall_{a}"], rc).pvalue)} for a in otros]
    d = pd.read_csv(dir_resultados() / "catalogo_completo_pareado.csv")
    d = pd.concat([d[(d["a"] != nombre) & (d["b"] != nombre)], pd.DataFrame(filas)], ignore_index=True)
    m = pd.read_csv(dir_resultados() / "catalogo_completo_por_modelo.csv")
    m = pd.concat([m[m["modelo"] != nombre], pd.DataFrame([{
        "modelo": nombre, "ndcg@10_full": nd.mean(), "recall@10_full": rc.mean(),
        "hit@10_frio_full": np.mean(frio), "hit@10_calido_full": np.mean(calido),
        "proporcion_sin_historial_en_listas": nuevos}])], ignore_index=True)
    print("\n" + pd.DataFrame(filas).round(4).to_string(index=False))
    m.to_csv(dir_resultados() / "catalogo_completo_por_modelo.csv", index=False)
    d.to_csv(dir_resultados() / "catalogo_completo_pareado.csv", index=False)
    previo[f"ndcg_{nombre}"], previo[f"recall_{nombre}"] = nd, rc
    np.savez(ruta_npz, **previo)


if __name__ == "__main__":
    main()
