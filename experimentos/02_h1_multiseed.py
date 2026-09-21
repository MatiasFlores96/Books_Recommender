"""Validacion estadistica (plan, seccion 6.3, punto 2): 10 seeds de Two-Tower
vs CF clasico, comparando NDCG@10 y Recall@10 por usuario con un test de
Wilcoxon pareado (mismo usuario evaluado por ambos modelos) en cada seed.

La configuracion NO se escribe aca: sale de `src/config_final.py`, que es la
fuente unica de verdad. Este docstring llego a enumerar una config
(`content_source=ambos`, sin `autor` ni `editorial`, epochs=5) que dejo de ser
la vigente, mientras el codigo ya leia la correcta -- documentacion mintiendo
sobre codigo correcto. Si hace falta saber con que corrio una tabla, el dato
esta en la config, no aca.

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

from src.config_final import cargar_datos, crear_modelo
from src.evaluation.evaluator import evaluate

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def main():
    # PROTOCOLO COMUN y config final via src/config_final.py -- unica fuente de
    # verdad. 2026-09-13: este script cargaba `train.parquet` en vez de
    # `train_comun.parquet` y construia el Two-Tower con sus parametros
    # escritos a mano, asi que habia quedado desincronizado de los numeros
    # reportados. Es exactamente el drift que config_final existe para evitar.
    train, test, universo_libros = cargar_datos(split="test", comun=True)

    filas = []
    for seed in SEEDS:
        print(f"\n=== seed {seed} ===")

        cf = crear_modelo("cf_classic", seed=seed)
        cf.fit(train)
        # train=train -> excluye del pool de negativos los libros que el
        # lector ya puntuo en train (fix del evaluador, 2026-09-09), y deriva
        # train_libros para la segmentacion cold/warm.
        m_cf = evaluate(cf, test, universo_libros, seed=seed, train=train)

        tt = crear_modelo("two_tower", seed=seed)
        tt.fit(train)
        m_tt = evaluate(tt, test, universo_libros, seed=seed, train=train)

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
