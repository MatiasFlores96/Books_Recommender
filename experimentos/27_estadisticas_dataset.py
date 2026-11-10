"""Estadisticas del dataset y de las particiones (secciones 3.1, 3.3 y 3.4 de la
tesis; 2026-09-24).

Todos los numeros descriptivos del Cap. 3 salen de aca, no de calculos
sueltos: Tabla 3.1 (entidades), la dispersion y las distribuciones del 3.1,
Tabla 3.2 (particiones), Tabla 3.3 (protocolo comun), las proporciones de
cold-start del 3.4 y las medianas de candidatos del 3.9.

Detalles que el texto de la tesis da por sentados:
  - Las interacciones se cuentan como pares (lector, libro) UNICOS entre la
    tabla principal y el test congelado: 18.310 de los 18.419 pares del test
    tambien estan en la tabla principal (el refresh volvio a traer 2025-26).
  - La dispersion se mide sobre el entrenamiento del protocolo comun
    (lectores x libros de train_comun).
  - "Lotes": grupos de 4 o mas puntuaciones de un mismo lector con la misma
    fecha (carga retrospectiva).

Uso:  python experimentos/27_estadisticas_dataset.py
Salida: resultados/estadisticas_dataset.csv (una fila por estadistica) y
resultados/distribuciones_dataset.csv (las dos distribuciones de la Figura 3.1)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import dir_resultados

P = Path(__file__).resolve().parents[1] / "data" / "processed"


def main():
    filas = []

    def anotar(seccion, estadistica, valor):
        filas.append({"seccion": seccion, "estadistica": estadistica, "valor": valor})
        print(f"  [{seccion}] {estadistica}: {valor}")

    inter = pd.read_parquet(P / "interacciones.parquet")
    test = pd.read_parquet(P / "interacciones_test.parquet")
    libros = pd.read_parquet(P / "libros.parquet")
    lectores = pd.read_parquet(P / "lectores.parquet")
    criticas = pd.read_parquet(P / "criticas.parquet")
    universo = pd.read_parquet(P / "universo.parquet")

    # ---------------------------------------------------------------- 3.1
    todas = pd.concat([inter, test]).drop_duplicates(["id_lector", "id_libro"])
    compartidos = len(set(zip(test.id_lector, test.id_libro)) & set(zip(inter.id_lector, inter.id_libro)))
    anotar("3.1", "libros en la tabla", len(libros))
    anotar("3.1", "libros con resumen", int(libros.resumen.notna().sum()))
    anotar("3.1", "libros con al menos una puntuacion", todas.id_libro.nunique())
    anotar("3.1", "universo de evaluacion", len(universo))
    anotar("3.1", "lectores registrados", len(lectores))
    anotar("3.1", "lectores con al menos una puntuacion", todas.id_lector.nunique())
    anotar("3.1", "puntuaciones unicas (lector, libro)", len(todas))
    anotar("3.1", "pares del test tambien en la tabla principal", compartidos)
    anotar("3.1", "criticas", len(criticas))
    anotar("3.1", "libros con critica", criticas.id_libro.nunique())
    fechas = pd.to_datetime(todas.fecha, errors="coerce")
    anotar("3.1", "rango de fechas", f"{fechas.min().date()} a {fechas.max().date()}")

    por_libro = todas.groupby("id_libro").size()
    por_lector = todas.groupby("id_lector").size()
    top = por_libro.sort_values(ascending=False)
    anotar("3.1", "mediana de puntuaciones por libro", float(por_libro.median()))
    anotar("3.1", "% de libros con una sola puntuacion", round((por_libro == 1).mean() * 100, 1))
    anotar("3.1", "% de interacciones del 1% de libros mas popular",
           round(top.head(int(len(top) * 0.01)).sum() / top.sum() * 100, 1))
    anotar("3.1", "mediana de puntuaciones por lector", float(por_lector.median()))
    anotar("3.1", "maximo de puntuaciones de un lector", int(por_lector.max()))
    anotar("3.1", "media de la puntuacion", round(float(todas.rating.mean()), 2))
    anotar("3.1", "puntuacion mas frecuente", int(todas.rating.mode()[0]))
    anotar("3.1", "% de puntuaciones entre 6 y 10", round(todas.rating.between(6, 10).mean() * 100, 1))

    f = pd.to_datetime(inter.fecha, errors="coerce").dt.date
    lote = inter.groupby(["id_lector", f]).id_libro.transform("size")
    anotar("3.1", "% de puntuaciones en lotes de 4+ (mismo lector y fecha)", round((lote >= 4).mean() * 100, 1))

    train_c = pd.read_parquet(P / "train_comun.parquet")
    densidad = len(train_c) / (train_c.id_lector.nunique() * train_c.id_libro.nunique())
    anotar("3.1", "dispersion de la matriz de entrenamiento (%)", round((1 - densidad) * 100, 2))

    # ---------------------------------------------------------------- 3.3 y 3.4
    for nombre in ["train", "test", "train_tune", "validation"]:
        crudo = pd.read_parquet(P / f"{nombre}.parquet")
        comun = pd.read_parquet(P / f"{nombre}_comun.parquet")
        fe = pd.to_datetime(crudo.fecha, errors="coerce")
        anotar("3.3", f"{nombre}: periodo", f"{fe.min().date()} a {fe.max().date()}")
        anotar("3.3", f"{nombre}: interacciones / lectores / libros",
               f"{len(crudo)} / {crudo.id_lector.nunique()} / {crudo.id_libro.nunique()}")
        anotar("3.4", f"{nombre}: protocolo comun, interacciones / lectores / libros",
               f"{len(comun)} / {comun.id_lector.nunique()} / {comun.id_libro.nunique()}")
        anotar("3.4", f"{nombre}: % de interacciones conservadas", round(len(comun) / len(crudo) * 100, 1))

    for evaluacion, entrenamiento in [("test", "train"), ("validation", "train_tune")]:
        ev = pd.read_parquet(P / f"{evaluacion}_comun.parquet")
        tr = pd.read_parquet(P / f"{entrenamiento}_comun.parquet")
        frio = ~ev.id_libro.isin(set(tr.id_libro))
        sin_historia = ~ev.id_lector.drop_duplicates().isin(set(tr.id_lector))
        anotar("3.4", f"{evaluacion}: % de interacciones sobre libros frios", round(frio.mean() * 100, 1))
        anotar("3.4", f"{evaluacion}: % de lectores sin historia", round(sin_historia.mean() * 100, 1))

    con_resumen = libros.resumen.notna().sum()
    anotar("3.4", "% de los libros con resumen que entran al universo", round(len(universo) / con_resumen * 100, 1))

    # ---------------------------------------------------------------- 3.9
    train, ev = train_c, pd.read_parquet(P / "test_comun.parquet")
    u = set(universo.id_libro)
    hist = train[train.id_libro.isin(u)].groupby("id_lector").id_libro.nunique()
    lectores_ev = ev.id_lector.unique()
    n_full = len(u) - hist.reindex(lectores_ev).fillna(0).to_numpy()
    rel = ev.groupby("id_lector").id_libro.nunique().reindex(lectores_ev).to_numpy()
    anotar("3.9", "mediana de candidatos, negativos muestreados", int(100 + np.median(rel)))
    anotar("3.9", "mediana de candidatos, catalogo completo", int(np.median(n_full)))

    salida = dir_resultados() / "estadisticas_dataset.csv"
    pd.DataFrame(filas).to_csv(salida, index=False)
    print(f"\nGuardado en {salida}")

    # 2026-11-06: distribuciones de la Figura 3.1 (puntuaciones y cola larga),
    # sobre las mismas puntuaciones unicas que las estadisticas del 3.1
    dist = []
    for v, p in todas.rating.value_counts(normalize=True).sort_index().items():
        dist.append({"distribucion": "puntuacion", "grupo": str(int(v)), "libros": np.nan, "puntuaciones": p})
    tramos = [(1, 1, "1"), (2, 2, "2"), (3, 5, "3 a 5"), (6, 20, "6 a 20"), (21, 100, "21 a 100"),
              (101, np.inf, "Más de 100")]
    for lo, hi, etq in tramos:
        en = por_libro[(por_libro >= lo) & (por_libro <= hi)]
        dist.append({"distribucion": "puntuaciones_por_libro", "grupo": etq,
                     "libros": len(en) / len(por_libro), "puntuaciones": en.sum() / por_libro.sum()})
    salida = dir_resultados() / "distribuciones_dataset.csv"
    pd.DataFrame(dist).to_csv(salida, index=False)
    print(f"Guardado en {salida}")


if __name__ == "__main__":
    main()
