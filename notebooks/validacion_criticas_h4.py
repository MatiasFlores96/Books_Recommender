"""Paso 2 del plan de trabajo de julio, que no esta en el repo: validar si el
sentimiento del texto de las criticas correlaciona con el rating numerico del
mismo lector, antes de comprometerse a usar el texto como fuente de contenido
para la hipotesis H4 del plan.

Corre sobre una muestra de `criticas` (no las 103.792 completas, por costo de
inferencia en CPU) usando pysentimiento (robertuito, es).
"""

import sqlite3
from pathlib import Path

import pandas as pd
from pysentimiento import create_analyzer

DATA_DB = Path(__file__).resolve().parents[1] / "data" / "raw" / "data.db"
SAMPLE_SIZE = 5000
SEED = 42


def load_sample() -> pd.DataFrame:
    with sqlite3.connect(DATA_DB) as con:
        df = pd.read_sql(
            "SELECT id_critica, id_libro, texto, rating FROM criticas "
            "WHERE rating IS NOT NULL AND length(texto) >= 10",
            con,
        )
    return df.sample(n=SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)


def main():
    df = load_sample()
    print(f"Muestra: {len(df)} criticas con rating y texto (>=10 caracteres)")

    analyzer = create_analyzer(task="sentiment", lang="es")

    textos = df["texto"].tolist()
    preds = analyzer.predict(textos)

    df["sentimiento_label"] = [p.output for p in preds]
    # score continuo: P(POS) - P(NEG), en [-1, 1]
    df["sentimiento_score"] = [
        p.probas["POS"] - p.probas["NEG"] for p in preds
    ]

    # No se versiona (.gitignore): guarda el texto completo de las criticas.
    out_path = Path(__file__).resolve().parent / "criticas_sentimiento_sample.csv"
    df.to_csv(out_path, index=False)
    print(f"Guardado: {out_path}")

    corr_pearson = df["sentimiento_score"].corr(df["rating"], method="pearson")
    corr_spearman = df["sentimiento_score"].corr(df["rating"], method="spearman")
    print(f"\nCorrelacion Pearson (score continuo vs rating): {corr_pearson:.3f}")
    print(f"Correlacion Spearman (score continuo vs rating): {corr_spearman:.3f}")

    print("\nRating promedio por label de sentimiento:")
    print(df.groupby("sentimiento_label")["rating"].agg(["mean", "std", "count"]))

    print("\nDistribucion de labels:")
    print(df["sentimiento_label"].value_counts(normalize=True))


if __name__ == "__main__":
    main()
