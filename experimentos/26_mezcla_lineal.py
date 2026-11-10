"""Mezcla lineal CF + content-based con la configuracion final (2026-09-23).

La prueba de la mezcla lineal (puntaje = alpha * CF + (1 - alpha) *
content-based) estaba medida en el experimento 07 con el content-based que
ordenaba por NOTA PREDICHA, no con el de la configuracion final (similitud al
perfil del lector, adoptado en la v8). Para la tesis solo entran pruebas
medidas con las configuraciones finales, asi que se repite aca.

Igual que en el experimento 07:
  - CF rankea con ALS (rank_mode="als"), el backend que CF usa para rankear en
    toda la tesis; los dos puntajes se normalizan min-max por lector dentro de
    sus candidatos antes de mezclarlos (ver hybrid.py);
  - validacion (train_tune -> validation), protocolo comun.
Como el umbral del hibrido conmutado (experimento 11): 3 semillas de
evaluacion. Los dos submodelos se entrenan UNA vez, porque alpha solo entra
al puntuar.

alpha = 1 es CF puro y alpha = 0, content-based puro: sirven de control
(tienen que dar lo mismo que esos modelos solos en validacion).

Uso:  python -u experimentos/26_mezcla_lineal.py
Salida: resultados/mezcla_lineal_cf_cb.csv
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config_final import CONFIG_FINAL, cargar_datos, dir_resultados
from src.evaluation.evaluator import evaluate
from src.models.hybrid import HybridRecommender

ALPHAS = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]
SEEDS = [42, 1, 2]


class SoloRanking:
    """Delega el ordenamiento y saltea la prediccion de puntuaciones, que esta
    tabla no usa (evaluate() la calcula siempre, fila por fila). Las metricas
    de ranking no cambian. (2026-11-06)"""

    def __init__(self, modelo):
        self.modelo = modelo

    def rank_topk(self, *args, **kwargs):
        return self.modelo.rank_topk(*args, **kwargs)

    def predict_rating(self, *args):
        return 0.0


def main():
    train, val, universo = cargar_datos(split="validation", comun=True)
    cb = CONFIG_FINAL["content_based"]
    print(f"validacion: train_tune={len(train):,} validation={len(val):,}", flush=True)
    t0 = time.time()
    h = HybridRecommender(alpha=1.0, content_source=cb["content_source"], rank_mode="als",
                          cb_ranking=cb["ranking"], cb_pesos_atributos=cb.get("pesos_atributos"),
                          criticas_variant="tune", seed=42)
    h.fit(train)
    print(f"submodelos entrenados ({time.time() - t0:.0f}s)", flush=True)

    filas = []
    for alpha in ALPHAS:
        h.alpha = alpha
        for seed in SEEDS:
            t0 = time.time()
            r = evaluate(SoloRanking(h), val, universo, train=train, seed=seed)
            filas.append({"alpha": alpha, "seed": seed, "ndcg@10": r["ndcg@10"],
                          "recall@10": r["recall@10"],
                          "hitrate@10_cold": r.get("hitrate@10_cold"),
                          "hitrate@10_warm": r.get("hitrate@10_warm")})
            print(f"  alpha={alpha:.1f} seed={seed:<3d} ndcg@10={r['ndcg@10']:.4f} "
                  f"hit frio={r.get('hitrate@10_cold', float('nan')):.4f}  ({time.time() - t0:.0f}s)",
                  flush=True)
            pd.DataFrame(filas).to_csv(dir_resultados() / "mezcla_lineal_cf_cb.csv", index=False)

    d = pd.DataFrame(filas)
    print("\nPROMEDIO SOBRE", len(SEEDS), "SEMILLAS")
    print(d.groupby("alpha")[["ndcg@10", "recall@10", "hitrate@10_cold", "hitrate@10_warm"]]
          .mean().round(4).to_string())
    print(f"\nGuardado en {dir_resultados() / 'mezcla_lineal_cf_cb.csv'}")


if __name__ == "__main__":
    main()
