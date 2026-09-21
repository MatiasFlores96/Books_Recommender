"""El sentimiento del texto como ESCALAR, no como embedding (2026-09-17).

Septima representacion de criticas que se prueba, y la unica que no las usa
como vector de 768 dimensiones.

La hipotesis: la señal de preferencia que hay en el texto de una critica puede
ser esencialmente UNIDIMENSIONAL -- le gusto o no le gusto -- y 768 dimensiones
la diluyen entre ejes que no hablan de preferencia. Ademas, un vector de 768
compite con el resumen por la representacion del item; un escalar no puede
desplazarlo.

Tres cosas ya medidas la respaldan:

  1. La validacion de H4 (2026-08-31) dio correlacion sentimiento-rating de
     0,564, con rating promedio monotono por etiqueta (NEG 5.64, NEU 7.04,
     POS 8.15). Esa señal existe y nunca se uso en un modelo.
  2. TODAS las variantes de criticas probadas mejoran el hit CALIDO y destruyen
     el FRIO, de forma monotona: con polaridad el hit calido es el mas alto de
     toda la tanda (0.2404 contra 0.2058 de la base) y el frio cae a 0.0114.
     La señal existe; lo que falla es el precio que se paga por ella.
  3. La ventana de contexto (2026-09-17): ampliar el texto de entrada de 128 a
     512 tokens no cambia nada, o sea que la señal que el modelo extrae del
     contenido es GRUESA. Un escalar es la granularidad mas gruesa posible.

Lo que esta prueba NO puede resolver: el cold-start. Ese limite es estructural
-- un libro frio es frio porque nada le paso antes del corte, asi que cualquier
texto sobre el es posterior y no existe al momento de predecir. Medido: 0 de
2.516 libros frios de test tiene una critica utilizable. Esta prueba solo puede
mover el rendimiento en items CON historia, que es justo donde las mediciones
dicen que la señal esta.

Por eso el script reporta frio y calido por separado: el agregado podria ocultar
una mejora real en calido si viene con cualquier costo en frio.

Requiere haber corrido antes:
    python -m src.models.content_based sentimiento

Uso:  python -u experimentos/19_sentimiento_escalar.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import cargar_datos, crear_modelo
from src.evaluation.evaluator import evaluate

SEEDS = [42, 1, 2]
RUIDO = 0.003
SALIDA = Path(__file__).resolve().parents[1] / "resultados"
PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"

CONFIGS = {
    "base (config final)":     {},
    "+ sentimiento escalar":   {"use_sentimiento": True},
}


def main():
    f = PROCESSED / "sentimiento_por_libro_tune.parquet"
    if not f.exists():
        print("FALTA %s\nCorrer antes:  python -m src.models.content_based sentimiento" % f.name)
        return
    d = pd.read_parquet(f)
    print("cobertura del sentimiento: {:,}/{:,} libros del universo ({:.1%})".format(
        int(d.tiene.sum()), len(d), d.tiene.mean()))
    print("  polaridad media de los que tienen: {:+.3f}\n".format(
        d.loc[d.tiene == 1, "polaridad"].mean()), flush=True)

    train, val, universo = cargar_datos(split="validation", comun=True)
    print("PROTOCOLO COMUN -- train_tune={:,} validation={:,}\n".format(len(train), len(val)),
          flush=True)

    filas = []
    for nombre, ov in CONFIGS.items():
        print("=" * 70)
        print(nombre, ov, flush=True)
        for seed in SEEDS:
            t0 = time.time()
            m = crear_modelo("two_tower", seed=seed, criticas_variant="tune", **ov)
            m.fit(train)
            r = evaluate(m, val, universo, train=train, seed=seed)
            print("  seed {:<3d} ndcg={:.4f} recall={:.4f} cold={:.4f} warm={:.4f}  ({:.0f}s)".format(
                seed, r["ndcg@10"], r["recall@10"],
                r.get("hitrate@10_cold", np.nan), r.get("hitrate@10_warm", np.nan),
                time.time() - t0), flush=True)
            filas.append({"config": nombre, "seed": seed, "ndcg@10": r["ndcg@10"],
                          "recall@10": r["recall@10"],
                          "hit_cold": r.get("hitrate@10_cold", np.nan),
                          "hit_warm": r.get("hitrate@10_warm", np.nan)})
        pd.DataFrame(filas).to_csv(SALIDA / "sentimiento_escalar.csv", index=False)

    d = pd.DataFrame(filas)
    m = d.groupby("config", sort=False)[["ndcg@10", "recall@10", "hit_cold", "hit_warm"]].mean()
    print("\n" + "=" * 70)
    print("RESUMEN ({} seeds)\n".format(len(SEEDS)))
    print(m.round(4).to_string())

    p = d.pivot(index="seed", columns="config", values="ndcg@10")
    delta = p["+ sentimiento escalar"] - p["base (config final)"]
    pw = d.pivot(index="seed", columns="config", values="hit_warm")
    dw = pw["+ sentimiento escalar"] - pw["base (config final)"]
    print("\n  NDCG   por seed: " + "  ".join("{:+.4f}".format(v) for v in delta) +
          "   media {:+.4f}, gana {}/{}".format(delta.mean(), (delta > 0).sum(), len(delta)))
    print("  calido por seed: " + "  ".join("{:+.4f}".format(v) for v in dw) +
          "   media {:+.4f}, gana {}/{}".format(dw.mean(), (dw > 0).sum(), len(dw)))

    print()
    if delta.mean() > RUIDO and (delta > 0).all():
        print("  => ADOPTAR: supera el ruido y gana en todas las semillas.")
    elif dw.mean() > RUIDO and (dw > 0).all():
        print("  => El agregado no se mueve pero el hit CALIDO si, de forma consistente.")
        print("     Es exactamente lo que predecia la hipotesis: la señal esta donde el item")
        print("     tiene historia. Vale reportarlo aunque no se adopte la config.")
    else:
        print("  => NO adoptar: no supera el ruido (~{:.3f}).".format(RUIDO))
        print("     Con esto, las SIETE representaciones de criticas probadas dan negativo,")
        print("     incluida la mas barata posible. H4 queda cerrada con un rango de")
        print("     representaciones mucho mas amplio que el del plan original.")
    print("\nGuardado en {}/sentimiento_escalar.csv".format(SALIDA))


if __name__ == "__main__":
    main()
