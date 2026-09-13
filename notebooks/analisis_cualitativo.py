"""Analisis cualitativo (plan, seccion 6.3.5): 3 casos de usuario representativos
-- muy activo, cold-start, gustos nicho -- mostrando recomendaciones concretas
de cada modelo lado a lado, contra lo que el lector realmente puntuo en test.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.models.popularity import PopularityRecommender
from src.models.cf_classic import CFClassicRecommender
from src.models.content_based import ContentBasedRecommender
from src.models.two_tower import TwoTowerRecommender

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

USUARIOS = {
    "Muy activo": "lohengrin",
    "Cold-start (nuevo en test)": "tommycaceres",
    "Gustos nicho (Poesia/teatro)": "jdebabel",
}


def main():
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    universo = pd.read_parquet(PROCESSED_DIR / "universo.parquet")
    libros = universo.set_index("id_libro")
    universo_libros = universo["id_libro"].tolist()

    modelos = {}
    print("Entrenando modelos sobre train completo...")
    m = PopularityRecommender(); m.fit(train); modelos["Popularidad"] = m
    m = CFClassicRecommender(seed=42); m.fit(train); modelos["CF clasico"] = m
    m = ContentBasedRecommender(content_source="resumen"); m.fit(train); modelos["Content-based"] = m
    m = TwoTowerRecommender(content_source="criticas_texto", cs_drop=0.3, emb_dim=128, seed=42)
    m.fit(train); modelos["Two-Tower"] = m
    print("Listo.\n")

    with open(Path(__file__).resolve().parent / "analisis_cualitativo_resultados.txt", "w", encoding="utf-8") as f:
        for etiqueta, id_lector in USUARIOS.items():
            f.write(f"{'='*80}\n{etiqueta}: {id_lector}\n{'='*80}\n")

            hist_train = train[train.id_lector == id_lector]
            f.write(f"Interacciones en train: {len(hist_train)}\n")
            if len(hist_train) > 0:
                generos = hist_train["id_libro"].map(libros["genero"]).value_counts()
                f.write(f"Generos favoritos (train): {dict(generos.head(3))}\n")

            reales = test[test.id_lector == id_lector].sort_values("rating", ascending=False)
            f.write(f"\nLo que puntuo en TEST ({len(reales)} libros):\n")
            for _, r in reales.head(8).iterrows():
                titulo = libros.loc[r.id_libro, "titulo"] if r.id_libro in libros.index else "(sin metadata)"
                genero = libros.loc[r.id_libro, "genero"] if r.id_libro in libros.index else "?"
                f.write(f"  [{r.rating}/10] {titulo}  ({genero})\n")

            candidatos = universo_libros
            f.write(f"\nTop-5 recomendados por cada modelo (sobre {len(candidatos)} candidatos, universo completo):\n")
            for nombre, modelo in modelos.items():
                top5 = modelo.rank_topk(id_lector, candidatos, 5)
                f.write(f"\n  --- {nombre} ---\n")
                for id_libro in top5:
                    titulo = libros.loc[id_libro, "titulo"] if id_libro in libros.index else id_libro
                    genero = libros.loc[id_libro, "genero"] if id_libro in libros.index else "?"
                    acerto = " <-- coincide con lo que puntuo en test" if id_libro in set(reales.id_libro) else ""
                    f.write(f"    {titulo}  ({genero}){acerto}\n")
            f.write("\n\n")

    print("Guardado: analisis_cualitativo_resultados.txt")


if __name__ == "__main__":
    main()
