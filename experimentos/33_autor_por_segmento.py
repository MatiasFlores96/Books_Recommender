"""Mecanismo del autor en el Two-Tower: aciertos en libros sin historial segun su
autor aparezca o no en el entrenamiento (seccion 4.6 de la tesis; 2026-10-13).

La ablacion (experimento 29) muestra que sin el autor cae el acierto en libros
sin historial y sube un poco en los libros con historial. Si el mecanismo es
que un libro nuevo hereda el embedding de su autor, la perdida tiene que
concentrarse en los libros sin historial cuyo autor ya esta en el
entrenamiento. Los de autor desconocido reciben un vector nulo de autor, asi
que para ellos el atributo no aporta senal y puede incluso restar.

Misma construccion que la ablacion: validacion, tres semillas, configuracion
final contra la variante sin autor. Se separan las interacciones de validacion
en tres segmentos: libro sin historial con autor conocido, libro sin historial
con autor desconocido y libro con historial.

Uso:  python -u experimentos/33_autor_por_segmento.py   (~25 min)
Salida: resultados/autor_por_segmento.csv  (una fila por variante, semilla y segmento)
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config_final import cargar_datos, crear_modelo, dir_resultados
from src.evaluation.evaluator import evaluate

SEEDS = [42, 1, 2]
VARIANTES = {"final": {}, "sin_autor": {"use_autor": False}}
P = Path(__file__).resolve().parents[1] / "data" / "processed"


def main():
    train, val, universo = cargar_datos(split="validation", comun=True)
    libros = pd.read_parquet(P / "libros.parquet").set_index("id_libro")
    libros_train = set(train["id_libro"])
    autores_train = set(libros.loc[libros.index.isin(libros_train), "autor"].dropna())

    def segmento(libro):
        if libro in libros_train:
            return "con historial"
        return "sin historial, autor conocido" if libros["autor"].get(libro) in autores_train \
            else "sin historial, autor desconocido"

    filas = []
    for nombre, extra in VARIANTES.items():
        for seed in SEEDS:
            t0 = time.time()
            modelo = crear_modelo("two_tower", seed=seed, criticas_variant="tune", **extra)
            modelo.fit(train)
            r = evaluate(modelo, val, universo, train=train, seed=seed)
            a = pd.DataFrame(r["_aciertos_por_item"], columns=["id_lector", "id_libro", "hit"])
            a["segmento"] = a["id_libro"].map(segmento)
            for seg, g in a.groupby("segmento"):
                filas.append({"variante": nombre, "seed": seed, "segmento": seg,
                              "interacciones": len(g), "hit@10": g["hit"].mean()})
            print(f"  {nombre:10s} seed={seed:2d} ndcg@10={r['ndcg@10']:.4f} "
                  + " ".join(f"{f['segmento']}={f['hit@10']:.4f}" for f in filas[-3:])
                  + f" ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(filas).to_csv(dir_resultados() / "autor_por_segmento.csv", index=False)

    d = pd.DataFrame(filas)
    m = d.groupby(["segmento", "variante"])["hit@10"].mean().unstack()
    m["dif"] = m["sin_autor"] - m["final"]
    m["interacciones"] = d[d.seed == SEEDS[0]].groupby("segmento")["interacciones"].first()
    print("\n" + m.round(4).to_string())


if __name__ == "__main__":
    main()
