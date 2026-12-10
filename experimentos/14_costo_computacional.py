"""Costo computacional de cada modelo (2026-09-16).

El capitulo compara los modelos por precision y no dice nada de lo que
cuestan. Es la pregunta que hace cualquiera que quiera desplegar esto: el router
necesita DOS modelos entrenados y DOS inferencias por recomendacion para ganarle
a CF en NDCG. Vale la pena?

Se mide lo que decide un despliegue:
  - tiempo de ENTRENAMIENTO (una vez, o cada re-entrenamiento periodico)
  - tiempo de INFERENCIA por usuario (en cada request, es lo que ve el usuario)
  - PARAMETROS del modelo, como proxy de memoria

La inferencia se mide sobre el catalogo completo, que es el escenario real: un
sistema desplegado no tiene 100 candidatos preseleccionados, tiene que ordenar
lo que haya. Medir inferencia con 100 candidatos subestimaria el costo de los
modelos que escalan mal.

Advertencia honesta sobre estos numeros: son de UNA maquina (CPU, 8 hilos, sin
GPU) y de implementaciones que no estan optimizadas para produccion -- un
Two-Tower real precomputa los embeddings de item y resuelve la busqueda con un
indice ANN, no con un producto punto contra todo el catalogo. Sirven para
comparar ORDENES DE MAGNITUD entre modelos, no como cifras de referencia.

Uso:  python -u experimentos/14_costo_computacional.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config_final import MODELOS_TABLA_MAESTRA, cargar_datos, crear_modelo, dir_resultados

SEED = 42
N_USUARIOS_INFERENCIA = 50
SALIDA = dir_resultados()

ETIQUETAS = {
    "aleatorio": "Aleatorio", "user_knn": "User-kNN", "baseline_only": "BaselineOnly",
    "pmf": "PMF", "nmf": "NMF", "svd": "SVD", "bpr_mf": "BPR-MF", "ease": "EASE",
    "popularity": "Popularidad", "content_based": "Content-based", "item_knn": "Item-kNN",
    "cf_classic": "ALS", "neural_cf_regression": "Neural CF (reg)",
    "neural_cf_ranking": "Neural CF (rank)", "two_tower_regression": "Two-Tower (reg)",
    "two_tower": "Two-Tower (rank)", "router": "ROUTER",
}


def contar_parametros(modelo) -> int:
    """Parametros aprendidos, como proxy de memoria.

    Cada libreria guarda lo suyo con nombres distintos, asi que hay que ir a
    buscarlos uno por uno; la version inicial de esta funcion devolvia 0 para
    CF, item-kNN y content-based porque solo conocia los atributos de los
    modelos de keras. Se recorre el objeto en vez de asumir nombres.

    Criterio: lo que el modelo APRENDIO y tiene que tener en memoria para
    puntuar -- incluidas las matrices dispersas, donde se cuentan los valores
    almacenados (nnz). Para item-kNN eso es la matriz de similitud item-item,
    que es lo que realmente ocupa; contar solo arrays densos lo dejaba en cero. Los embeddings de contenido pre-entrenados
    (sentence-transformers) se cuentan aparte en `parametros_externos` porque no
    los aprendio este modelo -- son un insumo compartido, y mezclarlos haria
    parecer que content-based y el Two-Tower "aprendieron" 37M de parametros que
    en realidad vienen de un modelo de lenguaje de terceros."""
    total = 0
    # arrays propios (perfiles de contenido, matrices de similitud; `P` es la
    # matriz densa item-item de EASE, la mas pesada de todas). Los
    # `user_embeddings` e `item_embeddings` del Two-Tower NO se cuentan: son la
    # salida de las torres, precalculada al final del fit para puntuar rapido,
    # y no parametros. Sumarlos llevaba el Two-Tower de 5,2 M a 12,8 M
    # (corregido el 2026-12-09; sus pesos ya se cuentan abajo, con keras).
    for attr in ("user_content_profile", "similitud", "P"):
        v = getattr(modelo, attr, None)
        if isinstance(v, np.ndarray):
            total += int(v.size)
    # matrices dispersas: item-kNN guarda la similitud item-item (S) y la matriz
    # de interacciones (X). Se cuentan los valores efectivamente almacenados
    # (nnz), que es lo que ocupa memoria. La version anterior de esta funcion
    # devolvia 0 para item-kNN por ignorar las dispersas, y lo dejaba pareciendo
    # el modelo mas liviano de la tabla cuando es de los mas pesados.
    for attr in ("S", "X", "similitudes", "interacciones"):
        v = getattr(modelo, attr, None)
        if sp.issparse(v):
            total += int(v.nnz)
    # keras (Neural CF, Two-Tower)
    m = getattr(modelo, "model", None)
    if m is not None and hasattr(m, "weights"):
        total += int(sum(np.prod(w.shape) for w in m.weights))
    # implicit ALS (CF, ranking)
    als = getattr(modelo, "als", None)
    if als is not None:
        for f in ("user_factors", "item_factors"):
            v = getattr(als, f, None)
            if v is not None:
                total += int(np.asarray(v).size)
    # implicit BPR (BPR-MF): los factores viven en `modelo`
    bpr = getattr(modelo, "modelo", None)
    if bpr is not None:
        for f in ("user_factors", "item_factors"):
            v = getattr(bpr, f, None)
            if v is not None:
                total += int(np.asarray(v).size)
    # surprise: `svd` en CF, `algo` en los modelos de surprise_models.py
    # (PMF, NMF, BaselineOnly, SVD++). yj es el termino implicito de SVD++.
    # Los sesgos bu y bi solo cuentan si el modelo los usa: PMF (SVD con
    # biased=False) y NMF los guardan igual, en cero (corregido el 2026-12-09;
    # BaselineOnly no tiene `biased` y siempre los usa)
    for svd in (getattr(modelo, "svd", None), getattr(modelo, "algo", None)):
        if svd is None:
            continue
        sesgos = getattr(svd, "biased", True)
        for f in ("pu", "qi", "bu", "bi", "yj"):
            if f in ("bu", "bi") and not sesgos:
                continue
            v = getattr(svd, f, None)
            if v is not None and np.ndim(v) > 0:
                total += int(np.asarray(v).size)
    # estadisticas por item (Popularidad) y estructuras de vecindad (item-kNN)
    for attr in ("media_por_libro", "conteo_por_libro", "vecinos", "lector_libros",
                 "lector_ratings"):
        v = getattr(modelo, attr, None)
        if isinstance(v, dict):
            total += sum(len(x) if hasattr(x, "__len__") else 1 for x in v.values())
    # content-based con atributos (2026-11-06): la suma de puntuaciones de cada
    # lector por autor, editorial y genero, como los perfiles de arriba
    v = getattr(modelo, "_suma_lector", None)
    if isinstance(v, dict):
        total += sum(len(d) for por_lector in v.values() for d in por_lector.values())
    # el router no tiene parametros propios: son los de sus dos componentes
    for sub in ("cf", "tt"):
        v = getattr(modelo, sub, None)
        if v is not None:
            total += contar_parametros(v)
    return total


def parametros_externos(modelo) -> int:
    """Embeddings pre-entrenados que el modelo USA pero no aprendio (los 48.943 x
    768 de sentence-transformers). Se reportan aparte: son un costo de memoria
    real al desplegar, pero no capacidad aprendida por este modelo."""
    v = getattr(modelo, "content_embeddings", None)
    if not isinstance(v, np.ndarray):
        v = getattr(modelo, "embeddings", None)
    externos = int(v.size) if isinstance(v, np.ndarray) else 0
    for sub in ("cf", "tt"):
        s = getattr(modelo, sub, None)
        if s is not None:
            externos += parametros_externos(s)
    return externos


def main():
    train, test, universo = cargar_datos(split="test", comun=True)
    historial = train.groupby("id_lector")["id_libro"].apply(set).to_dict()
    usuarios = sorted(test["id_lector"].unique())[:N_USUARIOS_INFERENCIA]
    catalogo = list(universo)
    print("PROTOCOLO COMUN -- train={:,} | catalogo={:,} items".format(len(train), len(catalogo)))
    print("inferencia medida sobre {} usuarios, catalogo completo\n".format(len(usuarios)), flush=True)

    # --modelos clave1 clave2 ...: re-mide solo esos modelos y reemplaza sus
    # filas en el CSV existente (2026-11-06, para re-medir el hibrido sin SVD
    # sin volver a medir los demas)
    claves = MODELOS_TABLA_MAESTRA
    previas = []
    if "--modelos" in sys.argv:
        claves = sys.argv[sys.argv.index("--modelos") + 1:]
        assert claves and set(claves) <= set(MODELOS_TABLA_MAESTRA), claves
        previas = pd.read_csv(SALIDA / "costo_computacional.csv").to_dict("records")

    filas = []
    for clave in claves:
        # cf_classic se mide SOLO con ALS: en la tesis su SVD es la fila `svd`
        # (2026-09-24), y medirlo junto inflaria el costo de ALS. Lo mismo el
        # hibrido (2026-11-06): en la tesis es ALS + Two-Tower, sin SVD.
        extra = {"entrenar_svd": False} if clave in ("cf_classic", "router") else {}
        modelo = crear_modelo(clave, seed=SEED, **extra)
        t0 = time.perf_counter()
        modelo.fit(train)
        t_fit = time.perf_counter() - t0

        # inferencia: top-10 sobre el catalogo completo, excluyendo lo ya leido
        t1 = time.perf_counter()
        for u in usuarios:
            ya = historial.get(u, set())
            cand = [b for b in catalogo if b not in ya] if ya else catalogo
            modelo.rank_topk(u, cand, 10)
        t_inf = (time.perf_counter() - t1) / len(usuarios)

        n_par = contar_parametros(modelo)
        n_ext = parametros_externos(modelo)
        filas.append({"modelo": ETIQUETAS[clave], "clave": clave, "fit_s": t_fit,
                      "inferencia_ms": t_inf * 1000, "parametros": n_par,
                      "parametros_externos": n_ext})
        print("  {:18s} entrenamiento {:7.1f}s | inferencia {:8.1f} ms/usuario | "
              "{:>12,} parametros propios | {:>11,} externos".format(
                  ETIQUETAS[clave], t_fit, t_inf * 1000, n_par, n_ext), flush=True)
        nuevas = {f["clave"]: f for f in filas}
        todas = ([nuevas.get(p["clave"], p) for p in previas] if previas else filas)
        pd.DataFrame(todas).to_csv(SALIDA / "costo_computacional.csv", index=False)

    d = pd.DataFrame(todas).set_index("modelo")
    base = d.loc["ALS"]
    print("\n" + "=" * 78)
    print("RELATIVO A ALS (la baseline de ranking de referencia)\n")
    print("  {:18s} {:>12s} {:>14s} {:>14s}".format("modelo", "entrenamiento", "inferencia", "parametros"))
    for m in d.index:
        print("  {:18s} {:11.1f}x {:13.1f}x {:13.1f}x".format(
            m, d.loc[m, "fit_s"] / base["fit_s"],
            d.loc[m, "inferencia_ms"] / base["inferencia_ms"],
            d.loc[m, "parametros"] / max(base["parametros"], 1)))

    print("\n  La pregunta de despliegue, con los numeros de la tabla maestra:")
    # NDCG de la tabla maestra de test (01_tabla_maestra.py); antes estaban
    # copiados a mano y habian quedado los de una corrida vieja
    tm = pd.read_csv(SALIDA / "tabla_maestra.csv").set_index("modelo")["ndcg@10"]
    ndcg = {"ALS": tm["CF clasico"], "Two-Tower (rank)": tm["Two-Tower (ranking)"],
            "ROUTER": tm["ROUTER"]}
    for m in ["Two-Tower (rank)", "ROUTER"]:
        if m in d.index:
            print("    {:18s} +{:.4f} de NDCG sobre ALS, a cambio de {:.1f}x entrenamiento "
                  "y {:.1f}x inferencia".format(
                      m, ndcg[m] - ndcg["ALS"],
                      d.loc[m, "fit_s"] / base["fit_s"],
                      d.loc[m, "inferencia_ms"] / base["inferencia_ms"]))
    print("\n  Advertencia: CPU de 8 hilos, implementaciones no optimizadas para")
    print("  produccion (un Two-Tower real precomputa embeddings y usa un indice ANN).")
    print("  Comparar ordenes de magnitud, no tomar las cifras como referencia.")
    print("\nGuardado en {}/costo_computacional.csv".format(SALIDA))


if __name__ == "__main__":
    main()
