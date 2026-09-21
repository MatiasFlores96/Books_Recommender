"""Re-validacion de los resultados NEGATIVOS obtenidos en condiciones superadas.

Observacion de Matt (2026-09-14): "eso que decis que lo habiamos probado antes
fue con unos datos mas viejos, habria que probar y descartar todo con los datos
actuales". Es correcto, y la auditoria lo confirma:

| prueba                  | cuando | en que condiciones                          |
|-------------------------|--------|---------------------------------------------|
| ablation de torres v2   | 09-09  | sin fuga, pero SIN `autor`, sin protocolo    |
|                         |        | comun y con epochs=5                        |
| torre de usuario/items  | 09-08  | CON FUGA de criticas                        |
| hibrido lineal CF+CB    | 09-08  | ANTES del fix del scoring medio de           |
|                         |        | content_based, que tambien tocaba hybrid.py |

Un resultado negativo obtenido con una configuracion peor no es un resultado
negativo sobre la configuracion actual: "solo-contenido pierde contra hibrida"
se midio sin la feature que despues resulto la mas valiosa (`autor`), y el
hibrido se barrio con un bug que mandaba los items sin embedding al medio del
ranking en vez de al fondo.

Se re-corre todo con la config final actual, 3 seeds, protocolo comun,
criticas_variant="tune", sobre validation. `test` NO se toca.

Uso:  python -u experimentos/07_revalidacion_negativos.py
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

# Cada entrada re-pregunta algo que ya se habia "descartado".
CONFIGS = {
    "hibrida (config final)":      {},
    # use_genero=False es obligatorio aca: el one-hot de genero se concatena
    # al embedding de contenido, asi que sin content_source no tiene donde ir.
    # Los categoricos tampoco: sin contenido no existe la ContentItemTower.
    "solo-ID (sin contenido)":     {"content_source": None, "use_genero": False,
                                    "use_autor": False, "use_editorial": False},
    "solo-contenido (sin ID)":     {"use_id": False},
    "torre usuario = items":       {"use_user_content": True, "user_content_source": "items"},
    # 2026-09-16: esta variante se habia medido en 05_features_nuevas, cuya base
    # es anterior a la adopcion de `editorial` (0.4149 contra 0.4190). Vive aca
    # porque pertenece a la ablacion de TORRES, y toda esa tabla tiene que salir
    # de una sola corrida con una sola base -- mezclar bases era justo el error
    # que hacia incomparables las filas entre si.
    "torre usuario = texto propio": {"use_user_content": True, "user_content_source": "criticas"},
}


# 2026-09-16: una corrida con --solo escribia al MISMO csv que la completa y
# la pisaba, dejando el archivo con las filas de una sola config (paso de
# verdad). Las corridas parciales van a su propio archivo.
def main(solo: str | None = None):
    configs = CONFIGS if not solo else {k: v for k, v in CONFIGS.items() if solo.lower() in k.lower()}
    assert configs, f"ninguna config matchea {solo!r}"
    train, val, universo = cargar_datos(split="validation", comun=True)
    print(f"PROTOCOLO COMUN -- train_tune={len(train):,} validation={len(val):,}\n", flush=True)

    filas = []
    for nombre, ov in configs.items():
        print(f"{'='*72}\n{nombre}   {ov}", flush=True)
        for seed in SEEDS:
            t0 = time.time()
            try:
                m = crear_modelo("two_tower", seed=seed, criticas_variant="tune", **ov)
                m.fit(train)
                r = evaluate(m, val, universo, seed=seed, train=train)
            except Exception as e:
                print(f"  seed {seed}: FALLA {type(e).__name__}: {e}", flush=True)
                continue
            print(f"  seed {seed:<3d} ndcg={r['ndcg@10']:.4f} recall={r['recall@10']:.4f} "
                  f"cold={r.get('hitrate@10_cold', np.nan):.4f} "
                  f"warm={r.get('hitrate@10_warm', np.nan):.4f}  ({time.time()-t0:.0f}s)", flush=True)
            filas.append({"config": nombre, "seed": seed, "ndcg@10": r["ndcg@10"],
                          "recall@10": r["recall@10"],
                          "hit_cold": r.get("hitrate@10_cold", np.nan),
                          "hit_warm": r.get("hitrate@10_warm", np.nan)})
        pd.DataFrame(filas).to_csv(
            Path(__file__).resolve().parents[1] / "resultados" / ("revalidacion_negativos.csv" if not solo
             else "revalidacion_negativos_parcial.csv"),
            index=False)

    # --- hibrido lineal CF + content-based, con content_based YA ARREGLADO ---
    print(f"\n{'='*72}\nHIBRIDO LINEAL CF+CB (barrido de alpha, con el fix de scoring)", flush=True)
    try:
        assert not solo, "omitido en corrida parcial (--solo)"
        from src.models.hybrid import HybridRecommender
        for alpha in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]:
            t0 = time.time()
            # rank_mode="als": el modo fiel al CF real (el ranking de CF lo
            # hace ALS, no el SVD) -- es el que se uso en el barrido original.
            h = HybridRecommender(alpha=alpha, seed=42, content_source="resumen",
                                  rank_mode="als", criticas_variant="tune")
            h.fit(train)
            r = evaluate(h, val, universo, seed=42, train=train)
            print(f"  alpha={alpha:<4.1f} ndcg={r['ndcg@10']:.4f} "
                  f"cold={r.get('hitrate@10_cold', np.nan):.4f}  ({time.time()-t0:.0f}s)", flush=True)
            filas.append({"config": f"hibrido alpha={alpha}", "seed": 42,
                          "ndcg@10": r["ndcg@10"], "recall@10": r["recall@10"],
                          "hit_cold": r.get("hitrate@10_cold", np.nan),
                          "hit_warm": r.get("hitrate@10_warm", np.nan)})
    except Exception as e:
        print(f"  hibrido: FALLA {type(e).__name__}: {e}", flush=True)

    d = pd.DataFrame(filas)
    d.to_csv(Path(__file__).resolve().parents[1] / "resultados" / ("revalidacion_negativos.csv" if not solo
             else "revalidacion_negativos_parcial.csv"),
             index=False)
    print(f"\n{'='*72}\nRESUMEN\n")
    print(d.groupby("config", sort=False)[["ndcg@10", "recall@10", "hit_cold", "hit_warm"]]
          .mean().round(4).to_string())


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", default=None,
                    help="corre solo las configs cuyo nombre contenga este texto")
    main(ap.parse_args().solo)
