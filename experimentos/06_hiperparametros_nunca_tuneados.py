"""Los hiperparametros del Two-Tower que NUNCA entraron a una grilla (2026-09-14).

Motivo (observacion de Matt): al re-tunear bajo protocolo comun se descubrio
que Popularidad corria con `m=20`, un default del primer dia jamas barrido --
una baseline subtuneada, que es la critica de Dacrema et al. (2019). Al
auditar el Two-Tower con el mismo criterio aparece el espejo: OCHO parametros
suyos corren tambien con el default del primer dia y nunca estuvieron en
ninguna grilla.

    l2=0.0   learning_rate=1e-3   batch_size=8192   lr_schedule=False
    num_hard_negatives=None   cat_drop=0.0   cat_dim=emb_dim//4   use_id=True

Detalle incomodo: la variante de REGRESION del Two-Tower si tiene `l2`
tuneado (0.001); la de RANKING nunca se pregunto y corre en 0.0.

La asimetria importa para la defensa: la correccion de Popularidad fue EN
CONTRA del resultado propio (subio la baseline), y esta va A FAVOR. Se hacen
las dos, y se reporta que se hicieron las dos -- ese es el argumento de que
el protocolo de tuning fue simetrico y no se eligio por conveniencia.

Metodo: coordenada a coordenada alrededor de la config final, 1 seed para el
barrido (mismo criterio que 03_tuning.py) y confirmacion con 3 seeds de lo que
supere el ruido de ~0.003. Sobre train_tune_comun -> validation_comun,
criticas_variant="tune". `test` NO se toca.

AVISO (2026-09-21): en la corrida que produjo `tuning_tt_nunca_tuneados.csv`,
los ejes `l2` y `learning_rate` fueron NO-OPS -- el l2 no entraba en la perdida
(TwoTower.compute_loss) y el optimizador ignoraba learning_rate sin
lr_schedule. Sus filas miden ruido entre corridas, no esos parametros. Ambos
bugs estan corregidos y los dos ejes se re-midieron en
experimentos/20_revision_de_modelos.py (l2=1e-5 gana 3/3; learning_rate ya
estaba en su optimo). El resto de los ejes de este script es valido.

Uso:  python -u experimentos/06_hiperparametros_nunca_tuneados.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import CONFIG_FINAL, cargar_datos, crear_modelo
from src.evaluation.evaluator import evaluate

RUIDO = 0.003  # desvio tipico entre fits del mismo seed, ver resultados.md
SEEDS_CONFIRMACION = [42, 1, 2]

GRILLA = {
    # regularizacion: el modelo tiene ~48k embeddings de item + 21k de autor,
    # l2=0 puede estar dejando capacidad sin controlar
    "l2": [1e-5, 1e-4, 1e-3],
    # con solo 10 epocas el lr pesa mucho y nunca se movio
    "learning_rate": [3e-4, 3e-3, 1e-2],
    # interactua con la loss BPR y con RemoveAccidentalHits (negativos in-batch)
    "batch_size": [2048, 4096, 16384],
    "lr_schedule": [True],
    # se descarto el 2026-09-08 pero CON FUGA y contra otro baseline, ademas de
    # reventar RAM con pools grandes; con n_negativos=8 el pool es chico
    "num_hard_negatives": [4],
    # Grupo C: dropout sobre los categoricos. `autor` mejora +68% los libros
    # frios de autor conocido pero EMPEORA -0,047 los de autor no visto.
    "cat_drop": [0.1, 0.3, 0.5],
    "cat_dim": [16, 64],
}


def evaluar(train, val, universo, seed=42, **ov):
    m = crear_modelo("two_tower", seed=seed, criticas_variant="tune", **ov)
    m.fit(train)
    return evaluate(m, val, universo, seed=seed, train=train)


def main():
    train, val, universo = cargar_datos(split="validation", comun=True)
    print(f"PROTOCOLO COMUN -- train_tune={len(train):,} validation={len(val):,}", flush=True)
    print(f"config final: {CONFIG_FINAL['two_tower']}\n", flush=True)

    t0 = time.time()
    base = evaluar(train, val, universo)["ndcg@10"]
    print(f"CONFIG ACTUAL -> ndcg@10={base:.4f}  ({time.time()-t0:.0f}s)\n", flush=True)

    filas = [{"parametro": "(config actual)", "valor": "-", "ndcg@10": base, "mejora": 0.0}]
    candidatos = []
    for param, valores in GRILLA.items():
        for v in valores:
            t0 = time.time()
            try:
                r = evaluar(train, val, universo, **{param: v})
            except Exception as e:
                print(f"  {param}={v}: FALLA ({type(e).__name__}: {e})", flush=True)
                continue
            mejora = r["ndcg@10"] - base
            marca = ("  <-- SUPERA EL RUIDO" if mejora > RUIDO
                     else "  (dentro del ruido)" if mejora > -RUIDO else "")
            print(f"  {param}={str(v):<10s} ndcg={r['ndcg@10']:.4f} ({mejora:+.4f}) "
                  f"cold={r.get('hitrate@10_cold', np.nan):.4f}{marca}  ({time.time()-t0:.0f}s)",
                  flush=True)
            filas.append({"parametro": param, "valor": str(v), "ndcg@10": r["ndcg@10"],
                          "mejora": mejora, "hit_cold": r.get("hitrate@10_cold", np.nan)})
            if mejora > RUIDO:
                candidatos.append((param, v))
        pd.DataFrame(filas).to_csv(
            Path(__file__).resolve().parents[1] / "resultados" / "tuning_tt_nunca_tuneados.csv",
            index=False)

    if not candidatos:
        print("\n=> ningun parametro nunca-tuneado supera el ruido: la config final SE SOSTIENE.")
        print("   Resultado negativo util: el Two-Tower NO estaba subtuneado en estos ejes.")
        return

    print(f"\n{'='*72}\nCONFIRMACION con {len(SEEDS_CONFIRMACION)} seeds "
          f"({len(candidatos)} candidato/s que superan el ruido)\n", flush=True)
    conf = []
    for param, v in candidatos:
        for seed in SEEDS_CONFIRMACION:
            r_base = evaluar(train, val, universo, seed=seed)["ndcg@10"]
            r_var = evaluar(train, val, universo, seed=seed, **{param: v})["ndcg@10"]
            print(f"  {param}={v} seed {seed}: base={r_base:.4f} variante={r_var:.4f} "
                  f"({r_var-r_base:+.4f})", flush=True)
            conf.append({"parametro": param, "valor": str(v), "seed": seed,
                         "base": r_base, "variante": r_var, "delta": r_var - r_base})
    d = pd.DataFrame(conf)
    print("\n=== veredicto ===")
    for (param, v), g in d.groupby(["parametro", "valor"]):
        gana = (g["delta"] > 0).sum()
        print(f"  {param}={v}: delta medio {g['delta'].mean():+.4f}, gana {gana}/{len(g)} seeds"
              f"{'  -> ADOPTAR' if gana == len(g) and g['delta'].mean() > RUIDO else '  -> no adoptar'}")
    d.to_csv(Path(__file__).resolve().parents[1] / "resultados" / "tuning_tt_confirmacion.csv",
             index=False)


if __name__ == "__main__":
    main()
