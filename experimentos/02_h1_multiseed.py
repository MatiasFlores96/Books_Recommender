"""Validacion estadistica (plan, seccion 6.3, punto 2): 10 seeds de Two-Tower
(config final 2026-09-08: content_source=ambos, cs_drop=0.3, emb_dim=128,
use_genero=True, n_negativos=8) vs CF clasico, comparando NDCG@10 por
usuario con un test de Wilcoxon pareado (mismo usuario evaluado por ambos
modelos) en cada seed.

2026-09-08: corrida con el evaluador arreglado (ver evaluator.py -- el
shuffle de `candidatos` antes de rank_topk, sin el cual los positivos
cold-start quedaban siempre primero en el fallback y NDCG/Recall/hit_cold
salian inflados para cualquier modelo con cobertura incompleta). Config final
actualizada con genero como feature explicita + n_negativos=8 (ambos dieron
mejora real en validacion, ver resultados.md).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.evaluation.evaluator import evaluate
from src.models.cf_classic import CFClassicRecommender
from src.models.two_tower import TwoTowerRecommender

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def main():
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    universo = pd.read_parquet(PROCESSED_DIR / "universo.parquet")
    universo_libros = universo["id_libro"].tolist()
    train_libros = set(train["id_libro"].unique())

    filas = []
    for seed in SEEDS:
        print(f"\n=== seed {seed} ===")

        cf = CFClassicRecommender(seed=seed)
        cf.fit(train)
        # train=train -> excluye del pool de negativos los libros que el
        # lector ya puntuo en train (fix del evaluador, 2026-09-09).
        m_cf = evaluate(cf, test, universo_libros, train_libros=train_libros, seed=seed, train=train)

        # 2026-09-09: resumen, no ambos -- sin la fuga de criticas, resumen gana
        # (ver resultados.md "Resultados post-fix"). criticas_variant="final"
        # (default) es el correcto para test.
        tt = TwoTowerRecommender(
            content_source="resumen", cs_drop=0.3, emb_dim=128,
            use_genero=True, use_autor=True, n_negativos=8, seed=seed,
        )
        tt.fit(train)
        m_tt = evaluate(tt, test, universo_libros, train_libros=train_libros, seed=seed, train=train)

        ndcg_cf = np.array(m_cf["_ndcg_por_usuario"])
        ndcg_tt = np.array(m_tt["_ndcg_por_usuario"])
        recall_cf = np.array(m_cf["_recall_por_usuario"])
        recall_tt = np.array(m_tt["_recall_por_usuario"])
        # Wilcoxon pareado POR USUARIO, para NDCG y (2026-09-09, antes faltaba)
        # tambien para Recall -- es el test que habla de la diferencia por
        # usuario; el test entre medias de seed (se calcula aparte sobre el
        # csv) solo mide consistencia frente a la aleatoriedad de entrenamiento.
        stat, p = wilcoxon(ndcg_tt, ndcg_cf)
        stat_r, p_r = wilcoxon(recall_tt, recall_cf)

        print(
            f"  NDCG@10 CF={ndcg_cf.mean():.4f}  TT={ndcg_tt.mean():.4f}  wilcoxon p={p:.4g} | "
            f"Recall@10 CF={recall_cf.mean():.4f}  TT={recall_tt.mean():.4f}  wilcoxon p={p_r:.4g}"
        )
        filas.append(
            {
                "seed": seed,
                "ndcg_cf": ndcg_cf.mean(),
                "ndcg_tt": ndcg_tt.mean(),
                "recall_cf": recall_cf.mean(),
                "recall_tt": recall_tt.mean(),
                "hit_cold_cf": m_cf.get("hitrate@10_cold", np.nan),
                "hit_cold_tt": m_tt.get("hitrate@10_cold", np.nan),
                "hit_warm_cf": m_cf.get("hitrate@10_warm", np.nan),
                "hit_warm_tt": m_tt.get("hitrate@10_warm", np.nan),
                "wilcoxon_stat": stat,
                "wilcoxon_p": p,
                "wilcoxon_recall_stat": stat_r,
                "wilcoxon_recall_p": p_r,
            }
        )

    df = pd.DataFrame(filas)
    print(f"\n=== resumen ({len(df)} seeds) ===")
    print(df.to_string(index=False))
    print(f"\nNDCG@10 CF:  {df['ndcg_cf'].mean():.4f} +/- {df['ndcg_cf'].std():.4f}")
    print(f"NDCG@10 TT:  {df['ndcg_tt'].mean():.4f} +/- {df['ndcg_tt'].std():.4f}")
    print(f"Recall@10 CF: {df['recall_cf'].mean():.4f} +/- {df['recall_cf'].std():.4f}")
    print(f"Recall@10 TT: {df['recall_tt'].mean():.4f} +/- {df['recall_tt'].std():.4f}")
    print(f"Hit cold CF/TT: {df['hit_cold_cf'].mean():.4f} / {df['hit_cold_tt'].mean():.4f}")
    print(f"seeds con wilcoxon NDCG por usuario p<0.05:   {(df['wilcoxon_p'] < 0.05).sum()} / {len(df)}")
    print(f"seeds con wilcoxon Recall por usuario p<0.05: {(df['wilcoxon_recall_p'] < 0.05).sum()} / {len(df)}")

    salida = Path(__file__).resolve().parents[1] / "resultados" / "multiseed_v5_comun.csv"
    salida.parent.mkdir(exist_ok=True)
    df.to_csv(salida, index=False)
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
