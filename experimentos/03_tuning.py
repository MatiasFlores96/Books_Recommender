"""Re-tuning de TODOS los modelos bajo el PROTOCOLO COMUN.

Por que existe este script (2026-09-13): hasta ahora los barridos de
hiperparametros se corrieron como comandos sueltos que no quedaron
guardados, y ademas se hicieron en distintos momentos -- la mayoria sobre
`train_tune`/`validation` sin filtrar, y solo item-kNN sobre los `_comun`.
La evaluacion final SI era uniforme (todos los modelos pasan por
`cargar_datos(comun=True)`), pero la SELECCION de hiperparametros no lo era.
Este script cierra esa inconsistencia y deja el barrido auditable.

Metodo: verificacion COORDENADA A COORDENADA. No es una busqueda exhaustiva
(seria ~10-15 h de computo) sino la pregunta que corresponde hacerse: con
todos los modelos sobre los mismos datos, cada hiperparametro elegido
sigue siendo el mejor de su entorno? Se varia uno por vez alrededor de la
config final y se compara contra ella. Si alguno se da vuelta, se adopta.

Todo corre sobre train_tune_comun -> validation_comun. `test` NO se toca.

Uso:
    python experimentos/03_tuning.py --modelo popularity
    python experimentos/03_tuning.py --modelo todos
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config_final import CONFIG_FINAL, cargar_datos, crear_modelo
from src.evaluation.evaluator import evaluate

# Que variar por modelo, alrededor de su config final. La metrica de
# seleccion es la que corresponde al objetivo de cada uno: RMSE para los de
# regresion, NDCG@10 para los de ranking.
GRILLAS = {
    # m alto no es un detalle: con m grande el promedio bayesiano se corre
    # hacia "libros muy valorados Y con mucho volumen" en vez de "mejor
    # promedio con poco respaldo", y eso rankea bastante mejor. El m=20
    # original (un default puesto el primer dia, nunca tuneado) resulto ser
    # claramente suboptimo -- la baseline estaba subtuneada frente al resto.
    "popularity": ({"m": [500, 1000, 2000, 5000, 10000]}, "ndcg@10"),
    # CF usa DOS backends: ALS para rankear y SVD para predecir rating. Los
    # parametros de uno no pueden mover la metrica del otro, asi que se
    # tunean por separado contra la metrica que les corresponde (en el primer
    # barrido se vio que svd_reg_all daba NDCG identico en los 3 valores:
    # correcto, porque el ranking ni toca el SVD).
    "cf_classic": (
        {"als_factors": [10, 20, 50], "als_regularization": [0.01, 0.05, 0.1],
         "als_iterations": [15, 30]},
        "ndcg@10",
    ),
    "cf_classic_rmse": (
        # ronda 1 (factores y regularizacion) en tuning_cf_classic_rmse_ronda1.csv
        {"svd_epochs": [40, 100], "svd_lr": [0.01], "svd_reg_all": [0.2, 0.3]}, "rmse"
    ),
    "item_knn": ({"k": [1000, 2000, 4000], "shrink": [500, 1000, 2000]}, "ndcg@10"),
    "content_based": (
        {"content_source": ["resumen", "ambos", "criticas_con_fallback"]}, "ndcg@10"
    ),
    "neural_cf_ranking": ({"epochs": [3, 5, 10], "l2": [0.0, 0.001]}, "ndcg@10"),
    "neural_cf_regression": ({"epochs": [10, 20, 30], "l2": [0.001, 0.01, 0.1]}, "rmse"),
    "two_tower": (
        {"content_source": ["resumen", "ambos"], "use_genero": [True, False],
         "use_autor": [True, False], "use_editorial": [True, False],
         "n_negativos": [4, 8, 16],
         "emb_dim": [64, 128], "cs_drop": [0.0, 0.3, 0.5], "epochs": [5, 10]},
        "ndcg@10",
    ),
    "two_tower_regression": ({"epochs": [5, 10, 20], "l2": [0.001, 0.01]}, "rmse"),
    "router": ({"umbral": [0, 5, 10, 20, 50]}, "ndcg@10"),
    # Modelos sumados el 2026-09-21 (pedido del director). Mismo protocolo:
    # barrido coordenada a coordenada alrededor del valor de partida, RMSE
    # para los que predicen nota y NDCG@10 para los que rankean.
    # Ronda 2 (alrededor de los ganadores de la ronda 1, archivada en
    # tuning_<modelo>_ronda1.csv): donde el optimo quedo en el borde de la
    # grilla, se extiende; donde varios ejes mejoraron a la vez, se verifica
    # la combinacion.
    "user_knn": ({"k": [1000], "shrink": [3000]}, "ndcg@10"),
    "ease": ({"lambda_": [1000.0, 2500.0, 5000.0], "valores": ["rating"]}, "ndcg@10"),
    "bpr_mf": ({"iterations": [200, 400], "factors": [128], "regularization": [0.003, 0.03],
                "learning_rate": [0.0025]}, "ndcg@10"),
    # Ronda 3: PMF seguia mejorando con mas epocas (borde de nuevo) y NMF con
    # mas regularizacion; el SVD de CF nunca habia barrido epocas ni tasa, y
    # BaselineOnly (solo sesgos) le ganaba en RMSE.
    "pmf": ({"n_epochs": [150, 250], "lr_all": [0.01]}, "rmse"),
    "nmf": ({"reg_pu": [0.6], "reg_qi": [0.6]}, "rmse"),
}
# Los modelos de contenido usan la variante "tune" de los embeddings de
# criticas (pares en train_tune), nunca la de train -- si no, las resenas del
# periodo de validacion entrarian en los vectores. Ver el fix de fuga.
USAN_CRITICAS = {"content_based", "two_tower", "two_tower_regression"}


def evaluar(clave, train, val, universo, **overrides):
    extra = {"criticas_variant": "tune"} if clave in USAN_CRITICAS else {}
    m = crear_modelo(clave, seed=42, **{**overrides, **extra})
    m.fit(train)
    return evaluate(m, val, universo, train=train)


def tunear(clave, train, val, universo) -> pd.DataFrame:
    grilla, metrica = GRILLAS[clave]
    mejor_es_min = metrica == "rmse"
    base = {k: v for k, v in CONFIG_FINAL[clave].items()}

    t0 = time.time()
    r = evaluar(clave, train, val, universo)
    valor_base = r[metrica]
    print(f"\n{'='*70}\n{clave}  (metrica de seleccion: {metrica})")
    print(f"  CONFIG ACTUAL -> {metrica}={valor_base:.4f}   ({time.time()-t0:.0f}s)", flush=True)

    filas = [{"modelo": clave, "parametro": "(config actual)", "valor": "-",
              metrica: valor_base, "mejora": 0.0}]

    for param, valores in grilla.items():
        for v in valores:
            if base.get(param) == v:
                continue  # ya medido como config actual
            t0 = time.time()
            try:
                r = evaluar(clave, train, val, universo, **{param: v})
            except Exception as e:
                print(f"  {param}={v}: FALLA ({type(e).__name__})", flush=True)
                continue
            val_m = r[metrica]
            mejora = (valor_base - val_m) if mejor_es_min else (val_m - valor_base)
            marca = "  <-- MEJOR" if mejora > 0 else ""
            print(f"  {param}={str(v):<22s} {metrica}={val_m:.4f}  ({mejora:+.4f}){marca}"
                  f"  ({time.time()-t0:.0f}s)", flush=True)
            filas.append({"modelo": clave, "parametro": param, "valor": str(v),
                          metrica: val_m, "mejora": mejora})

    d = pd.DataFrame(filas)
    mejores = d[d["mejora"] > 0]
    if mejores.empty:
        print(f"  => la config actual de {clave} SE SOSTIENE bajo el protocolo comun")
    else:
        print(f"  => OJO: {len(mejores)} variante(s) superan la config actual:")
        for _, f in mejores.sort_values("mejora", ascending=False).iterrows():
            print(f"       {f['parametro']}={f['valor']}  ({f['mejora']:+.4f})")
    return d


def main(modelo: str) -> None:
    train, val, universo = cargar_datos(split="validation", comun=True)
    print(f"PROTOCOLO COMUN -- train_tune={len(train):,} validation={len(val):,} "
          f"universo={len(universo):,}")
    claves = list(GRILLAS) if modelo == "todos" else [modelo]

    salida = Path(__file__).resolve().parents[1] / "resultados"
    salida.mkdir(exist_ok=True)
    for clave in claves:
        d = tunear(clave, train, val, universo)
        d.to_csv(salida / f"tuning_{clave}.csv", index=False)
    print(f"\nGuardado en {salida}/tuning_*.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="todos", choices=[*GRILLAS, "todos"])
    main(ap.parse_args().modelo)
