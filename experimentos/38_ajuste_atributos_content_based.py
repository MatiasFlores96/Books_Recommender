"""Ajuste de los pesos de autor, editorial y genero del content-based, por
semilla (Tabla A.2 y Tabla 3.7 de la tesis; 2026-11-06).

El experimento 36 eligio los pesos con un barrido por coordenadas sobre la
media de tres semillas de validacion (autor 100, editorial 1, genero 1) y solo
guardo esa media. La Tabla A.2 reporta el ajuste de los modelos de referencia
con la semilla 42, asi que este script repite el mismo barrido guardando el
NDCG@10 de cada semilla, y ademas hace el barrido con la semilla 42 sola para
verificar que elige los mismos pesos.

Reusa las piezas del experimento 36 (los bloques del puntaje de cada lector y
su espejo `ranking_cb`), asi que cada configuracion se evalua sin rearmar
candidatos. Control: el punto de partida (todos los pesos en 0) tiene que dar
el NDCG@10 del content-based de solo resumen.

Uso:  python -u experimentos/38_ajuste_atributos_content_based.py   (~5 min)
Salida: resultados/tuning_content_based_atributos.csv
"""

import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import cargar_datos, crear_modelo, dir_resultados
from src.evaluation.evaluator import evaluate
from src.models.content_based import ATRIBUTOS_LIBRO

_spec = importlib.util.spec_from_file_location(
    "e36", Path(__file__).resolve().parent / "36_autor_y_contenido.py")
e36 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e36)

SEEDS = [42, 1, 2]


def main():
    t0 = time.time()
    train, val, universo = cargar_datos(split="validation", comun=True)
    train_libros = set(train["id_libro"])
    cb = crear_modelo("content_based", criticas_variant="tune", pesos_atributos=None)
    cb.fit(train)
    cb_bloques = crear_modelo("content_based", criticas_variant="tune",
                              pesos_atributos={a: 1.0 for a in ATRIBUTOS_LIBRO})
    cb_bloques.fit(train)

    registros, nd_base = {}, {}
    for seed in SEEDS:
        reg = e36.RegistroBloques(cb_bloques)
        multi = e36.Multi({"Content-based": cb, "_bloques": reg})
        r = evaluate(multi, val, universo, train=train, seed=seed)
        nd_base[seed] = r["ndcg@10"]
        registros[seed] = reg.datos
        print(f"  seed {seed}: bloques registrados ({time.time() - t0:.0f}s)", flush=True)

    cache = {}

    def ndcg(pesos, seed):
        clave = (tuple(pesos[a] for a in ATRIBUTOS_LIBRO), seed)
        if clave not in cache:
            rk = {l: e36.ranking_cb(c, b, pesos, cb_bloques.media_global) for l, (c, b) in registros[seed].items()}
            cache[clave] = e36.metricas(rk, val, train_libros)[0].mean()
        return cache[clave]

    for seed in SEEDS:
        inicio = ndcg({a: 0.0 for a in ATRIBUTOS_LIBRO}, seed)
        assert np.isclose(inicio, nd_base[seed], rtol=0, atol=1e-12), (inicio, nd_base[seed])
    print("  control: con pesos en 0 reproduce el content-based de solo resumen", flush=True)

    def barrido(objetivo_seeds, etiqueta):
        pesos = {a: 0.0 for a in ATRIBUTOS_LIBRO}
        mejor = np.mean([ndcg(pesos, s) for s in objetivo_seeds])
        filas = [{"barrido": etiqueta, "pasada": 0, "atributo": "punto de partida", **pesos}]
        for pasada in range(1, 5):
            cambio = False
            for a in ATRIBUTOS_LIBRO:
                for valor in e36.GRILLA:
                    cand = {**pesos, a: valor}
                    v = np.mean([ndcg(cand, s) for s in objetivo_seeds])
                    if v > mejor + 1e-12:
                        mejor, pesos, cambio = v, cand, True
                filas.append({"barrido": etiqueta, "pasada": pasada, "atributo": a, **pesos})
            if not cambio:
                break
        return pesos, filas

    pesos_media, filas_media = barrido(SEEDS, "media de tres semillas")
    pesos_42, filas_42 = barrido([42], "semilla 42")
    filas = []
    for f in filas_media + filas_42:
        p = {a: f[a] for a in ATRIBUTOS_LIBRO}
        fila = {**f, **{f"ndcg@10_seed{s}": ndcg(p, s) for s in SEEDS}}
        fila["ndcg@10_media"] = np.mean([fila[f"ndcg@10_seed{s}"] for s in SEEDS])
        filas.append(fila)
    # cada peso de la grilla, con los otros dos en su valor elegido (para ver la curva)
    for a in ATRIBUTOS_LIBRO:
        for valor in e36.GRILLA:
            p = {**pesos_media, a: valor}
            filas.append({"barrido": "curva", "pasada": None, "atributo": a, **p,
                          **{f"ndcg@10_seed{s}": ndcg(p, s) for s in SEEDS},
                          "ndcg@10_media": np.mean([ndcg(p, s) for s in SEEDS])})
    d = pd.DataFrame(filas).rename(columns={a: f"peso_{a}" for a in ATRIBUTOS_LIBRO})
    d.to_csv(dir_resultados() / "tuning_content_based_atributos.csv", index=False)
    print(d[d["barrido"] != "curva"].round(4).to_string(index=False))
    print(f"\n  pesos (media de 3 semillas): {pesos_media}")
    print(f"  pesos (semilla 42):          {pesos_42}"
          + ("  -> los mismos" if pesos_42 == pesos_media else "  -> DISTINTOS, revisar"))
    print(f"  ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
