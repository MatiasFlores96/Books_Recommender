"""Re-validacion de lo que encontro la revision de la implementacion de los
modelos (2026-09-21).

La revision leyo el codigo de cada modelo contra su formulacion de referencia y
encontro cuatro cosas que afectan resultados o afirmaciones. Este script las
mide con el mismo protocolo que el resto del tuning:

  als  CF clasico. `alpha` (el peso de la confianza en ALS) nunca estuvo en la
       grilla y quedo en 1.0, y `als_factors=10` era el BORDE inferior de lo
       probado. Es la baseline mas fuerte: si estaba subtuneada, la ventaja
       del Two-Tower en H1 esta inflada.
  tt   Two-Tower de ranking. Los ejes `l2` y `learning_rate` del experimento 06
       eran no-ops (el l2 no entraba en la perdida; el optimizador ignoraba
       learning_rate). Sus "no supera el ruido" no probaron nada.
  ttr  Two-Tower de regresion. Su l2 "tuneado" (0.001) tampoco tuvo efecto.
  cb   Content-based. Rankeaba por rating predicho (promedio normalizado) en
       vez de por similitud al perfil, el content-based estandar para top-N.

Protocolo (el del 06): barrido con 1 seed sobre train_tune_comun ->
validation_comun; lo que supera el ruido (0.003) se confirma con 3 seeds y se
ADOPTA solo si gana en las 3. Test no decide nada: para lo que se adopte en
`als` y `cb` se mide una vez en test, solo para dimensionar el cambio.

Salida: resultados/revision_modelos_<parte>.csv, un archivo por parte (correr
una parte sola no pisa las otras).

Uso:  python -u experimentos/20_revision_de_modelos.py [--parte als tt ttr cb]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import cargar_datos, crear_modelo
from src.evaluation.evaluator import evaluate

RUIDO = 0.003
SEEDS_CONFIRMACION = [42, 1, 2]
SALIDA = Path(__file__).resolve().parents[1] / "resultados"
USAN_CRITICAS = {"content_based", "two_tower", "two_tower_regression"}

PARTES = {
    "als": ("cf_classic", "ndcg@10",
            [{"als_alpha": a, "als_factors": f} for a in (1.0, 3.0, 10.0, 30.0)
             for f in (5, 10, 20) if (a, f) != (1.0, 10)]),
    "tt": ("two_tower", "ndcg@10",
           [{"l2": v} for v in (1e-5, 1e-4, 1e-3)]
           + [{"learning_rate": v} for v in (3e-4, 3e-3, 1e-2)]),
    "ttr": ("two_tower_regression", "rmse", [{"l2": v} for v in (1e-4, 1e-3, 1e-2)]),
    "cb": ("content_based", "ndcg@10", [{"ranking": "perfil"}]),
}
DIMENSIONAR_EN_TEST = {"als", "cb"}


def correr(modelo, split, seed, **ov):
    train, ev, universo = cargar_datos(split=split, comun=True)
    if modelo in USAN_CRITICAS:
        ov = {"criticas_variant": "tune" if split == "validation" else "final", **ov}
    m = crear_modelo(modelo, seed=seed, **ov)
    m.fit(train)
    r = evaluate(m, ev, universo, train=train, seed=seed)
    return {k: r.get(k, np.nan) for k in
            ("ndcg@10", "recall@10", "hitrate@10_cold", "hitrate@10_warm", "rmse")}


def mejora(metrica, valor, base):
    """Positivo = mejor. RMSE se minimiza."""
    return base - valor if metrica == "rmse" else valor - base


def parte(nombre):
    modelo, metrica, grilla = PARTES[nombre]
    filas = []

    def anotar(fase, config, seed, split, r, t0):
        filas.append({"parte": nombre, "fase": fase, "config": config, "seed": seed,
                      "split": split, **r})
        print(f"  [{fase:12s}] {config:32s} seed {seed:<3d} {split:10s} "
              f"ndcg={r['ndcg@10']:.4f} recall={r['recall@10']:.4f} "
              f"cold={r['hitrate@10_cold']:.4f} warm={r['hitrate@10_warm']:.4f} "
              f"rmse={r['rmse']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(filas).to_csv(SALIDA / f"revision_modelos_{nombre}.csv", index=False)

    print(f"\n{'=' * 78}\n{nombre}: {modelo}, seleccion por {metrica}\n{'=' * 78}", flush=True)
    t0 = time.time()
    base = correr(modelo, "validation", 42)
    anotar("barrido", "(config final)", 42, "validation", base, t0)

    candidatos = []
    for ov in grilla:
        t0 = time.time()
        r = correr(modelo, "validation", 42, **ov)
        etiqueta = " ".join(f"{k}={v}" for k, v in ov.items())
        anotar("barrido", etiqueta, 42, "validation", r, t0)
        if mejora(metrica, r[metrica], base[metrica]) > RUIDO:
            candidatos.append((etiqueta, ov))

    adoptados = []
    if candidatos:
        bases = {42: base}
        for seed in SEEDS_CONFIRMACION[1:]:
            t0 = time.time()
            bases[seed] = correr(modelo, "validation", seed)
            anotar("confirmacion", "(config final)", seed, "validation", bases[seed], t0)
        for etiqueta, ov in candidatos:
            deltas = []
            for seed in SEEDS_CONFIRMACION:
                t0 = time.time()
                r = correr(modelo, "validation", seed, **ov)
                anotar("confirmacion", etiqueta, seed, "validation", r, t0)
                deltas.append(mejora(metrica, r[metrica], bases[seed][metrica]))
            gana = sum(d > 0 for d in deltas)
            veredicto = gana == len(deltas) and np.mean(deltas) > RUIDO
            print(f"  => {etiqueta}: mejora media {np.mean(deltas):+.4f}, gana {gana}/{len(deltas)}"
                  f" -> {'ADOPTAR' if veredicto else 'no adoptar'}", flush=True)
            if veredicto:
                adoptados.append((np.mean(deltas), etiqueta, ov))
    else:
        print("  => nada supera el ruido: la config final se sostiene", flush=True)

    if adoptados and nombre in DIMENSIONAR_EN_TEST:
        _, etiqueta, ov = max(adoptados, key=lambda a: a[0])
        print(f"\n  dimensionar en test (NO decide nada): {etiqueta}", flush=True)
        for et, o in [("(config final)", {}), (etiqueta, ov)]:
            t0 = time.time()
            anotar("test", et, 42, "test", correr(modelo, "test", 42, **o), t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parte", nargs="+", choices=list(PARTES), default=list(PARTES))
    for nombre in ap.parse_args().parte:
        parte(nombre)


if __name__ == "__main__":
    main()
