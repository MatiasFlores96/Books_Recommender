"""Perfil de los segmentos de libros por historial y cobertura de las criticas
(secciones 4.4 y 4.5 de la tesis; 2026-10-13).

4.4: el Two-Tower acierta mas en los libros SIN interacciones (hit@10 0.179) que
en los que tienen entre una y cinco. Para interpretarlo hace falta saber que
libros hay en cada segmento: cuantas interacciones de test concentra cada libro,
el año de edicion y si su autor y su editorial ya aparecen en el entrenamiento.

4.5: las criticas que se pueden usar son las de pares (lector, libro) de
entrenamiento. Un libro sin interacciones en train no tiene ninguna, por
construccion. Se mide, por segmento de historial, que proporcion de libros tiene
al menos una critica utilizable y cuantas tiene.

Uso:  python experimentos/30_perfil_segmentos_y_criticas.py
Salida: resultados/perfil_segmentos.csv  (una fila por segmento de historial)
        resultados/cobertura_criticas.csv (estadisticas generales)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import cargar_datos, dir_resultados

P = Path(__file__).resolve().parents[1] / "data" / "processed"
CORTES = [-1, 0, 1, 2, 5, 20, 100, np.inf]
SEGMENTOS = ["0", "1", "2", "3-5", "6-20", "21-100", "101+"]


def main():
    train, test, universo = cargar_datos(split="test", comun=True)
    libros = pd.read_parquet(P / "libros.parquet").set_index("id_libro")
    criticas = pd.read_parquet(P / "criticas.parquet")
    n_tr = train.groupby("id_libro").size()
    autores_train = set(libros.loc[libros.index.isin(n_tr.index), "autor"].dropna())
    editoriales_train = set(libros.loc[libros.index.isin(n_tr.index), "editorial"].dropna())

    # criticas utilizables: su par (lector, libro) esta en train
    pares = set(zip(train["id_lector"], train["id_libro"]))
    criticas = criticas[criticas["id_libro"].isin(set(universo))]
    util = criticas[[(a, b) in pares for a, b in zip(criticas["id_lector"], criticas["id_libro"])]]
    crit_por_libro = util.groupby("id_libro").size()

    t = test.assign(n=test["id_libro"].map(n_tr).fillna(0).astype(int))
    t["segmento"] = pd.cut(t["n"], CORTES, labels=SEGMENTOS)
    t["autor_en_train"] = t["id_libro"].map(libros["autor"]).isin(autores_train)
    t["editorial_en_train"] = t["id_libro"].map(libros["editorial"]).isin(editoriales_train)
    t["anio"] = t["id_libro"].map(libros["anio_edicion"])
    t["con_criticas"] = t["id_libro"].isin(crit_por_libro.index)
    g = t.groupby("segmento", observed=True)
    perfil = pd.DataFrame({
        "interacciones_test": g.size(),
        "libros": g["id_libro"].nunique(),
        "autor_en_train": g["autor_en_train"].mean(),
        "editorial_en_train": g["editorial_en_train"].mean(),
        "anio_edicion_mediana": g["anio"].median(),
        "editados_desde_2024": g["anio"].apply(lambda s: (s >= 2024).mean()),
        # proporcion de las interacciones del segmento que concentra el 10% de sus libros mas leidos
        "concentracion_top10": g["id_libro"].apply(
            lambda s: s.value_counts().head(max(1, int(s.nunique() * 0.1))).sum() / len(s)),
        "interacciones_con_criticas": g["con_criticas"].mean(),
    })
    perfil["interacciones_por_libro"] = perfil["interacciones_test"] / perfil["libros"]
    # sobre el catalogo de entrenamiento: libros con criticas y mediana de criticas
    cat = pd.DataFrame({"n": n_tr}).join(crit_por_libro.rename("criticas")).fillna(0)
    cat["segmento"] = pd.cut(cat["n"], CORTES, labels=SEGMENTOS)
    gc = cat.groupby("segmento", observed=True)
    perfil["libros_train_con_criticas"] = gc["criticas"].apply(lambda s: (s > 0).mean())
    perfil["mediana_criticas_si_tiene"] = gc["criticas"].apply(lambda s: s[s > 0].median())
    perfil.index.name = "segmento"
    print(perfil.round(3).to_string())
    perfil.to_csv(dir_resultados() / "perfil_segmentos.csv")

    frio = t["n"] == 0
    gen = pd.DataFrame([
        {"estadistica": "criticas del universo", "valor": len(criticas)},
        {"estadistica": "criticas con par en train", "valor": len(util)},
        {"estadistica": "libros del universo con criticas utilizables", "valor": len(crit_por_libro)},
        {"estadistica": "proporcion de libros del universo con criticas utilizables", "valor": len(crit_por_libro) / len(universo)},
        {"estadistica": "interacciones de test sobre libros con criticas", "valor": t["con_criticas"].mean()},
        {"estadistica": "idem, libros sin historial", "valor": t.loc[frio, "con_criticas"].mean()},
        {"estadistica": "idem, libros con historial", "valor": t.loc[~frio, "con_criticas"].mean()},
    ])
    print(gen.to_string(index=False))
    gen.to_csv(dir_resultados() / "cobertura_criticas.csv", index=False)


if __name__ == "__main__":
    main()
