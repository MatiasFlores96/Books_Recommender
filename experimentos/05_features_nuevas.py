"""Tres features nunca probadas, sobre validacion (2026-09-14).

Surgen de dos preguntas de Matt: "por que usamos solo autor en el two tower?"
y "por que no usamos las reviews?".

(A) EDITORIAL como embedding categorico. Mismo mecanismo que `autor` (se
    conoce para un libro nuevo) pero MUCHO mas cobertura en frio: 96,4% de las
    filas cold de test tienen editorial vista en train, contra 65,7% del autor.
    Apunta justo al segmento donde `autor` hoy EMPEORA (-0,047 NDCG en los
    libros frios de autor desconocido, ver resultados.md). Caveat medido:
    NMI(autor, editorial)=0,652, o sea que donde ambos se conocen aporta poco.

(B) CRITICAS POR POLARIDAD del lado item. Hoy el vector de un libro promedia
    todas sus criticas, mezclando la de 2/10 con la de 10/10 (desvio intra-libro
    del rating: 1,53). Se prueban dos centroides [positivas|negativas].

(C) CRITICAS DEL LADO USUARIO. El fracaso de H4 es del lado ITEM y tiene causa
    estructural: de los 2.516 libros cold de test, CERO tienen critica usable.
    Del lado lector el dato es el espejo: 86,6% de los usuarios de test tienen
    critica propia usable (mediana 8). Nunca se probo.
    Prior en contra: la torre de usuario con contenido de ITEMS dio negativo en
    las 4 metricas (2026-09-08). Pero eso agregaba el resumen editorial de los
    libros leidos, no lo que el lector escribio.

3 seeds por config: la diferencia esperable es chica y el Two-Tower tiene
~0,003 de ruido entre fits (ver resultados.md), asi que un solo seed no
alcanza para decidir. Todo sobre train_tune_comun -> validation_comun con
criticas_variant="tune". `test` NO se toca.

Uso:  python -u experimentos/05_features_nuevas.py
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

CONFIGS = {
    "base (autor, resumen)":       {},
    "sin categoricos":             {"use_autor": False},
    "solo editorial":              {"use_autor": False, "use_editorial": True},
    "autor + editorial":           {"use_editorial": True},
    "criticas polaridad":          {"content_source": "criticas_polaridad"},
    "resumen + crit. polaridad":   {"content_source": "ambos_polaridad"},
    "perfil lector = criticas":    {"use_user_content": True, "user_content_source": "criticas"},
}


def main():
    train, val, universo = cargar_datos(split="validation", comun=True)
    print(f"PROTOCOLO COMUN -- train_tune={len(train):,} validation={len(val):,} "
          f"universo={len(universo):,}\n", flush=True)

    filas = []
    for nombre, overrides in CONFIGS.items():
        print(f"{'='*72}\n{nombre}   {overrides}", flush=True)
        for seed in SEEDS:
            t0 = time.time()
            try:
                m = crear_modelo("two_tower", seed=seed, criticas_variant="tune", **overrides)
                m.fit(train)
                r = evaluate(m, val, universo, seed=seed, train=train)
            except Exception as e:
                print(f"  seed {seed}: FALLA {type(e).__name__}: {e}", flush=True)
                continue
            print(f"  seed {seed:<3d} ndcg={r['ndcg@10']:.4f} recall={r['recall@10']:.4f} "
                  f"cold={r.get('hitrate@10_cold', float('nan')):.4f} "
                  f"warm={r.get('hitrate@10_warm', float('nan')):.4f}  ({time.time()-t0:.0f}s)",
                  flush=True)
            filas.append({"config": nombre, "seed": seed, "ndcg@10": r["ndcg@10"],
                          "recall@10": r["recall@10"],
                          "hit_cold": r.get("hitrate@10_cold", np.nan),
                          "hit_warm": r.get("hitrate@10_warm", np.nan)})
        pd.DataFrame(filas).to_csv(
            Path(__file__).resolve().parents[1] / "resultados" / "features_nuevas.csv", index=False
        )

    d = pd.DataFrame(filas)
    resumen = d.groupby("config", sort=False).agg(["mean", "std"]).round(4)
    print(f"\n{'='*72}\nRESUMEN ({len(SEEDS)} seeds)\n")
    print(resumen[[("ndcg@10", "mean"), ("ndcg@10", "std"), ("recall@10", "mean"),
                   ("hit_cold", "mean"), ("hit_warm", "mean")]].to_string())
    base = d[d.config == "base (autor, resumen)"]["ndcg@10"].mean()
    print(f"\nvs base (ndcg {base:.4f}), ruido de referencia ~0.003:")
    for c, g in d.groupby("config", sort=False):
        if c == "base (autor, resumen)":
            continue
        delta = g["ndcg@10"].mean() - base
        marca = "  <-- supera el ruido" if delta > 0.003 else ("  (dentro del ruido)" if delta > -0.003 else "")
        print(f"  {c:28s} {delta:+.4f}{marca}")


if __name__ == "__main__":
    main()
