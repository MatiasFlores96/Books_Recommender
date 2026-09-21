"""¿Cuánto cuesta truncar el resumen a 128 tokens? (2026-09-17)

El modelo de embeddings corre con `max_seq_length=128`, que es el default de
sentence-transformers para esta arquitectura. Medido sobre una muestra de 3.000
resumenes: **el 69,6% excede ese limite y se descarta el 38,4% de los tokens**.
Y `resumen` es la fuente de contenido de la configuracion final, asi que el
Two-Tower entrena sobre texto cortado por la mitad.

Quedo anotado como limitacion el 2026-09-07 y nunca se midio. La razon que se
dio entonces -- "las pruebas de vecinos mas cercanos salen coherentes" -- es
evidencia floja: que Harry Potter devuelva otros Harry Potter no dice nada sobre
si el 38% descartado servia para RANKEAR.

El modelo esta basado en XLM-RoBERTa y admite 512 tokens, donde solo el 0,8% de
los resumenes excede. El cambio es una linea; lo caro es reencodear.

Este script compara las dos ventanas con TODO lo demas igual -- mismo modelo,
mismo texto, misma configuracion, mismas semillas. La unica diferencia son los
embeddings de entrada.

Se corre sobre validacion: es una decision de configuracion, no un resultado.
Si gana, hay que regenerar las tablas de test; si no supera el ruido, la
limitacion queda CERRADA con evidencia en vez de quedar como pendiente sin
medir -- que es valioso por si mismo.

Requiere haber corrido antes:
    python -m src.models.content_based resumen-512

Uso:  python -u experimentos/18_ventana_de_contexto.py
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


def main():
    faltan = [p for p in ("embeddings_resumen_512.npy", "embeddings_resumen_512_index.parquet")
              if not (PROCESSED / p).exists()]
    if faltan:
        print("FALTA: %s\nCorrer antes:  python -m src.models.content_based resumen-512" % faltan)
        return

    # cuanta cobertura tiene cada variante, antes de comparar nada
    for etq, f in [("128 (actual)", "embeddings_resumen.npy"), ("512", "embeddings_resumen_512.npy")]:
        e = np.load(PROCESSED / f, mmap_mode="r")
        print("  embeddings {:14s} {}".format(etq, e.shape))
    print()

    train, val, universo = cargar_datos(split="validation", comun=True)
    print("PROTOCOLO COMUN -- train_tune={:,} validation={:,}\n".format(len(train), len(val)), flush=True)

    filas = []
    for etq, fuente in [("128 (actual)", "resumen"), ("512", "resumen_512")]:
        print("=" * 70)
        print("ventana de contexto: {} tokens".format(etq), flush=True)
        for seed in SEEDS:
            t0 = time.time()
            m = crear_modelo("two_tower", seed=seed, content_source=fuente,
                             criticas_variant="tune")
            m.fit(train)
            r = evaluate(m, val, universo, train=train, seed=seed)
            print("  seed {:<3d} ndcg={:.4f} recall={:.4f} cold={:.4f} warm={:.4f}  ({:.0f}s)".format(
                seed, r["ndcg@10"], r["recall@10"],
                r.get("hitrate@10_cold", np.nan), r.get("hitrate@10_warm", np.nan),
                time.time() - t0), flush=True)
            filas.append({"ventana": etq, "seed": seed, "ndcg@10": r["ndcg@10"],
                          "recall@10": r["recall@10"],
                          "hit_cold": r.get("hitrate@10_cold", np.nan),
                          "hit_warm": r.get("hitrate@10_warm", np.nan)})
        pd.DataFrame(filas).to_csv(SALIDA / "ventana_de_contexto.csv", index=False)

    d = pd.DataFrame(filas)
    m = d.groupby("ventana", sort=False)[["ndcg@10", "recall@10", "hit_cold", "hit_warm"]].mean()
    print("\n" + "=" * 70)
    print("RESUMEN ({} seeds)\n".format(len(SEEDS)))
    print(m.round(4).to_string())

    p = d.pivot(index="seed", columns="ventana", values="ndcg@10")
    delta = p["512"] - p["128 (actual)"]
    print("\n  delta de NDCG por seed: " + "  ".join("{:+.4f}".format(v) for v in delta))
    print("  media {:+.4f}, gana {}/{} seeds".format(delta.mean(), (delta > 0).sum(), len(delta)))
    if delta.mean() > RUIDO and (delta > 0).all():
        print("\n  => ADOPTAR 512: supera el ruido y gana en todas las semillas.")
        print("     Implica regenerar las tablas de test con la fuente nueva.")
    elif delta.mean() > RUIDO:
        print("\n  => mejora en promedio pero no en todas las semillas: confirmar con mas seeds.")
    else:
        print("\n  => NO adoptar: la mejora no supera el ruido (~{:.3f}).".format(RUIDO))
        print("     El truncado a 128 tokens deja de ser un pendiente sin medir y pasa a ser")
        print("     una limitacion ACOTADA: se descarta el 38,4% del texto y no cambia el")
        print("     resultado. Eso es una afirmacion mas fuerte que no haberlo probado.")
    print("\nGuardado en {}/ventana_de_contexto.csv".format(SALIDA))


if __name__ == "__main__":
    main()
