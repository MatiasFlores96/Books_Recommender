"""Revision de la implementacion y del ajuste de SVD (2026-11-07, pedido de Matt).

Lo que se verifica, en validacion (train_tune -> validation, protocolo comun,
semilla 42 como el ajuste de la Tabla A.3):

  1. Consistencia del codigo:
     - `_estimar` (el puntaje vectorizado con el que SVD ordena) contra
       `estimate()` de surprise, en pares conocidos;
     - `predict_rating` contra la formula, incluido el recorte a 1-10 y los
       lectores y libros desconocidos;
     - el SVD de la fila `svd` contra el SVD interno de `cf_classic` (mismos
       parametros y semilla: tienen que predecir lo mismo).
  2. Los sesgos de los libros segun cuantas puntuaciones tienen, en SVD y en
     BaselineOnly. En el SGD de surprise la regularizacion encoge cada sesgo
     por un factor fijo, sin importar cuantas puntuaciones tenga el libro; en
     BaselineOnly (minimos cuadrados alternados) el encogimiento crece cuando
     el libro tiene pocas puntuaciones.
  3. RMSE de validacion de BaselineOnly, de SVD sin factores (solo sesgos, por
     SGD) y de la configuracion final de SVD.
  4. La grilla del ajuste hacia los valores que no se probaron: en la Tabla A.3
     el SVD final quedo en el borde inferior de factores (20), epocas (20) y
     tasa de aprendizaje (0,005). Barrido por coordenadas desde la
     configuracion final.

Uso:  python -u experimentos/39_revision_svd.py
Salida: resultados/revision_svd.csv
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import CONFIG_FINAL, cargar_datos, crear_modelo, dir_resultados
from src.models.surprise_models import SurpriseRecommender

SEED = 42


def rmse_validacion(modelo, val):
    pred = np.array([modelo.predict_rating(l, b) for l, b in zip(val["id_lector"], val["id_libro"])])
    return float(np.sqrt(np.mean((val["rating"].to_numpy(float) - pred) ** 2)))


def main():
    t0 = time.time()
    train, val, _ = cargar_datos(split="validation", comun=True)
    filas = []

    # ---------------------------------------------------------------- 1
    cfg = {k: v for k, v in CONFIG_FINAL["svd"].items() if k != "algoritmo"}
    svd = SurpriseRecommender("svd", seed=SEED, **cfg)
    svd.fit(train)
    a, ts = svd.algo, svd.trainset
    rng = np.random.default_rng(0)
    us = rng.choice(ts.n_users, 300, replace=False)
    dif_max = 0.0
    for u in us:
        items = rng.choice(ts.n_items, 50, replace=False)
        vec = svd._estimar(u, items)
        ref = np.array([a.estimate(u, i) for i in items])
        dif_max = max(dif_max, float(np.abs(vec - ref).max()))
    print(f"1a. _estimar vs estimate() de surprise: diferencia maxima {dif_max:.2e}", flush=True)

    # predict_rating: recorte y desconocidos
    pred = np.array([svd.predict_rating(l, b) for l, b in zip(val["id_lector"], val["id_libro"])])
    sin_recortar = np.array([
        ts.global_mean + (a.bu[svd.lector_idx[l]] if l in svd.lector_idx else 0)
        + (a.bi[svd.libro_idx[b]] if b in svd.libro_idx else 0)
        + (a.qi[svd.libro_idx[b]] @ a.pu[svd.lector_idx[l]] if l in svd.lector_idx and b in svd.libro_idx else 0)
        for l, b in zip(val["id_lector"], val["id_libro"])])
    esperado = np.clip(sin_recortar, 1, 10)
    lector_nuevo = ~val["id_lector"].isin(svd.lector_idx).to_numpy()
    libro_nuevo = ~val["id_libro"].isin(svd.libro_idx).to_numpy()
    print(f"1b. predict_rating vs formula recortada: diferencia maxima {np.abs(pred - esperado).max():.2e}; "
          f"recortadas a 10: {np.mean(sin_recortar > 10):.2%}, a 1: {np.mean(sin_recortar < 1):.2%}; "
          f"filas con lector nuevo {lector_nuevo.mean():.1%}, con libro nuevo {libro_nuevo.mean():.1%}", flush=True)

    cf = crear_modelo("cf_classic", seed=SEED)
    cf.fit(train)
    muestra = val.sample(3000, random_state=0)
    d_cf = max(abs(svd.predict_rating(l, b) - cf.predict_rating(l, b))
               for l, b in zip(muestra["id_lector"], muestra["id_libro"]))
    print(f"1c. fila svd vs SVD interno de cf_classic: diferencia maxima {d_cf:.2e}", flush=True)
    filas += [{"prueba": "consistencia _estimar vs surprise", "valor": dif_max},
              {"prueba": "consistencia predict_rating vs formula", "valor": float(np.abs(pred - esperado).max())},
              {"prueba": "svd vs cf_classic", "valor": d_cf}]

    # ---------------------------------------------------------------- 2
    base = SurpriseRecommender("baseline", seed=SEED)
    base.fit(train)
    n_por_libro = np.array([len(ts.ir[i]) for i in range(ts.n_items)])
    # el indice interno de baseline puede diferir: se mapea por id
    bi_base = np.array([base.algo.bi[base.libro_idx[ts.to_raw_iid(i)]] for i in range(ts.n_items)])
    print("\n2. |sesgo del libro| medio segun cuantas puntuaciones tiene en train_tune:", flush=True)
    for nombre, cond in [("1", n_por_libro == 1), ("2", n_por_libro == 2), ("3 a 5", (n_por_libro >= 3) & (n_por_libro <= 5)),
                         ("6 a 20", (n_por_libro >= 6) & (n_por_libro <= 20)), ("mas de 20", n_por_libro > 20)]:
        s, b = np.abs(a.bi[cond]).mean(), np.abs(bi_base[cond]).mean()
        print(f"   {nombre:10s} libros {cond.sum():6d} | SVD {s:.3f} | BaselineOnly {b:.3f}", flush=True)
        filas.append({"prueba": f"|b_i| medio, libros con {nombre} puntuaciones", "svd": s, "baseline": b,
                      "libros": int(cond.sum())})

    # ---------------------------------------------------------------- 3
    r_base = rmse_validacion(base, val)
    r_svd = rmse_validacion(svd, val)
    sin_factores = SurpriseRecommender("svd", seed=SEED, **{**cfg, "n_factors": 0})
    sin_factores.fit(train)
    r_sf = rmse_validacion(sin_factores, val)
    print(f"\n3. RMSE validacion: BaselineOnly {r_base:.4f} | SVD solo sesgos (SGD) {r_sf:.4f} | "
          f"SVD final {r_svd:.4f}", flush=True)
    filas += [{"prueba": "RMSE BaselineOnly", "valor": r_base}, {"prueba": "RMSE SVD solo sesgos", "valor": r_sf},
              {"prueba": "RMSE SVD final", "valor": r_svd}]

    # ---------------------------------------------------------------- 4
    grilla = {"n_factors": [1, 2, 5, 10, 20], "n_epochs": [3, 5, 10, 15, 20],
              "lr_all": [0.001, 0.002, 0.003, 0.005], "reg_all": [0.05, 0.1, 0.15, 0.3, 0.5]}
    cache = {}

    def evaluar(p):
        clave = tuple(sorted(p.items()))
        if clave not in cache:
            m = SurpriseRecommender("svd", seed=SEED, **p)
            m.fit(train)
            cache[clave] = rmse_validacion(m, val)
            filas.append({"prueba": "barrido", **p, "valor": cache[clave]})
            print(f"   {p} -> {cache[clave]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        return cache[clave]

    print("\n4. Barrido por coordenadas desde la configuracion final (RMSE de validacion, semilla 42):", flush=True)
    actual = dict(cfg)
    mejor = evaluar(actual)
    for pasada in range(3):
        cambio = False
        for h, valores in grilla.items():
            for v in valores:
                cand = {**actual, h: v}
                r = evaluar(cand)
                if r < mejor - 1e-6:
                    mejor, actual, cambio = r, cand, True
        print(f"   fin de la pasada {pasada + 1}: {actual} -> {mejor:.4f}", flush=True)
        if not cambio:
            break
    print(f"\n   configuracion final: {cfg} -> {r_svd:.4f}")
    print(f"   mejor encontrada:    {actual} -> {mejor:.4f}  (mejora {r_svd - mejor:+.4f})")
    filas.append({"prueba": "mejor configuracion", **actual, "valor": mejor})
    pd.DataFrame(filas).to_csv(dir_resultados() / "revision_svd.csv", index=False)
    print(f"\n({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
