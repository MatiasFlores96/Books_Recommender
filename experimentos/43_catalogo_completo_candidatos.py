"""Control en catalogo completo de las mejoras del Two-Tower y del hibrido
(validacion; 2026-11-08).

Los experimentos 40 a 42 eligen las mejoras con negativos muestreados, que es
el protocolo de la seccion 3.8. Pero la tesis sostiene que el hibrido supera a
ALS en los dos protocolos (seccion 4.8), y el catalogo completo puede ordenar
distinto a los modelos: con 48.868 candidatos, los libros sin historial que el
hibrido deja en manos del Two-Tower compiten contra todo el catalogo. Antes de
adoptar nada, este script mide en catalogo completo, sobre validacion (test no
se toca), el hibrido vigente y los candidatos.

Para no ordenar 48.868 libros una vez por hibrido, los percentiles de ALS y de
cada Two-Tower se calculan una sola vez por lector, con el mismo codigo que
RouterRecommender._percentil_modelo, y las combinaciones se arman con la misma
formula que RouterRecommender.rank_topk. La equivalencia se verifica contra la
clase en los primeros lectores (`--verificar`).

Uso:  python -u experimentos/43_catalogo_completo_candidatos.py [--seeds 42 1 2]
Salida: resultados/catalogo_completo_candidatos.csv
        resultados/catalogo_completo_candidatos_por_lector.parquet
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config_final import cargar_datos, crear_modelo, dir_resultados
from src.evaluation.metrics import ndcg_at_k, recall_at_k
from src.models.router import RouterRecommender

_spec = importlib.util.spec_from_file_location("e40", Path(__file__).resolve().parent / "40_mejoras_two_tower.py")
e40 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e40)

K = 10
# Las potencias 3 y 4 de la nota no superan a la cuadratica por mas del margen
# de ruido en el experimento 42, asi que no se miden aca.
TWO_TOWERS = {"TT vigente": {}, "TT nota^2": {"peso_nota": 2.0}}
# (nombre, Two-Tower, modo, umbral, peso de ALS)
HIBRIDOS = [("Híbrido conmutado u10 + TT vigente", "TT vigente", "switch", 10, 0.5)]
for _tt in TWO_TOWERS:
    if _tt != "TT vigente":
        HIBRIDOS.append((f"Híbrido conmutado u10 + {_tt}", _tt, "switch", 10, 0.5))
    for _u in (0, 5, 10, 20):
        for _p in (0.5, 0.6, 0.7, 0.8):
            HIBRIDOS.append((f"Híbrido mixto u{_u} pALS {_p:g} + {_tt}", _tt, "mixto", _u, _p))
REF_TT, REF_HIB = "TT vigente", "Híbrido conmutado u10 + TT vigente"


def percentiles(modelo, lector, candidatos):
    """Copia de RouterRecommender._percentil_modelo."""
    ranking = modelo.rank_topk(lector, candidatos, k=len(candidatos))
    posicion = {c: i for i, c in enumerate(ranking)}
    n = len(candidatos)
    return np.array([1.0 - posicion.get(c, n - 1) / max(n - 1, 1) for c in candidatos]), ranking


def combinar(modo, umbral, peso_cf, cf_rank, tt_rank, pop_cand):
    """Copia de la formula de RouterRecommender.rank_topk (devuelve indices)."""
    usa_tt = pop_cand <= umbral
    if modo == "mixto":
        scores = np.where(usa_tt, tt_rank, peso_cf * cf_rank + (1 - peso_cf) * tt_rank)
    else:
        scores = np.where(usa_tt, tt_rank, cf_rank)
    return np.argsort(scores)[::-1][:K]


def main(seeds, verificar):
    t0 = time.time()
    train, val, universo = cargar_datos(split="validation", comun=True)
    train_libros = set(train["id_libro"])
    pop = train.groupby("id_libro").size().to_dict()
    historial = train.groupby("id_lector")["id_libro"].apply(set).to_dict()
    lectores = sorted(val["id_lector"].unique())
    pos = {l: dict(zip(g["id_libro"], g["rating"])) for l, g in val.groupby("id_lector")}
    con_historial = np.array([l in historial for l in lectores])
    universo_arr = list(universo)
    filas, por_lector = [], []
    for seed in seeds:
        cf = crear_modelo("cf_classic", seed=seed, entrenar_svd=False)
        cf.fit(train)
        tts = {}
        for nombre, extra in TWO_TOWERS.items():
            e40.reiniciar_generador_keras()
            tts[nombre] = crear_modelo("two_tower", seed=seed, criticas_variant="tune", **extra)
            tts[nombre].fit(train)
            print(f"  seed {seed} {nombre} entrenado ({time.time() - t0:.0f}s)", flush=True)

        if verificar:
            for nombre_h, nombre_tt, modo, u, p in HIBRIDOS[:3] + HIBRIDOS[-3:]:
                ro = RouterRecommender(umbral=u, modo=modo, peso_cf=p, seed=seed, cf=cf, tt=tts[nombre_tt])
                ro.fit(train)
                for lector in lectores[:25]:
                    ya = historial.get(lector, set())
                    cand = [b for b in universo_arr if b not in ya] if ya else list(universo_arr)
                    pc = np.array([pop.get(c, 0) for c in cand])
                    cfr, _ = percentiles(cf, lector, cand)
                    ttr, _ = percentiles(tts[nombre_tt], lector, cand)
                    propio = [cand[i] for i in combinar(modo, u, p, cfr, ttr, pc)]
                    assert propio == ro.rank_topk(lector, cand, K), (nombre_h, lector)
            print("  verificacion contra RouterRecommender: identico", flush=True)

        tops = {n: {} for n in ["ALS", *TWO_TOWERS, *(h[0] for h in HIBRIDOS)]}
        for i, lector in enumerate(lectores):
            ya = historial.get(lector, set())
            cand = [b for b in universo_arr if b not in ya] if ya else list(universo_arr)
            pc = np.array([pop.get(c, 0) for c in cand])
            cfr, rk = percentiles(cf, lector, cand)
            tops["ALS"][lector] = rk[:K]
            ttr = {}
            for nombre, tt in tts.items():
                ttr[nombre], rk = percentiles(tt, lector, cand)
                tops[nombre][lector] = rk[:K]
            for nombre_h, nombre_tt, modo, u, p in HIBRIDOS:
                tops[nombre_h][lector] = [cand[j] for j in combinar(modo, u, p, cfr, ttr[nombre_tt], pc)]
            if (i + 1) % 400 == 0:
                print(f"    {i + 1}/{len(lectores)} lectores ({time.time() - t0:.0f}s)", flush=True)

        nds = {}
        for nombre, top in tops.items():
            nd = np.array([ndcg_at_k(pos[l], top[l], K) for l in lectores])
            rc = np.array([recall_at_k(set(pos[l]), top[l], K) for l in lectores])
            frio, calido = [], []
            for l in lectores:
                t = set(top[l])
                for b in pos[l]:
                    (frio if b not in train_libros else calido).append(b in t)
            recomendados = {b for l in lectores for b in top[l]}
            nds[nombre] = nd
            filas.append({"seed": seed, "modelo": nombre, "ndcg@10_full": nd.mean(),
                          "ndcg@10_full_con_historial": nd[con_historial].mean(), "recall@10_full": rc.mean(),
                          "hit@10_frio": np.mean(frio), "hit@10_calido": np.mean(calido),
                          "cobertura": len(recomendados) / len(universo_arr)})
            por_lector.append(pd.DataFrame({"seed": seed, "modelo": nombre, "id_lector": lectores, "ndcg@10": nd}))
        for f in filas:
            if f["seed"] != seed:
                continue
            nd = nds[f["modelo"]]
            for ref_nombre, col in ((REF_HIB, "hibrido_vigente"), ("ALS", "als")):
                ref = nds[ref_nombre]
                f[f"dif_vs_{col}"] = nd.mean() - ref.mean()
                f[f"p_vs_{col}"] = float(wilcoxon(nd, ref).pvalue) if not np.allclose(nd, ref) else np.nan
        print(f"  seed {seed} evaluada ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(filas).to_csv(dir_resultados() / "catalogo_completo_candidatos.csv", index=False)
        pd.concat(por_lector, ignore_index=True).to_parquet(
            dir_resultados() / "catalogo_completo_candidatos_por_lector.parquet", index=False)

    d = pd.DataFrame(filas)
    res = d.groupby("modelo", sort=False).agg(
        ndcg=("ndcg@10_full", "mean"), con_hist=("ndcg@10_full_con_historial", "mean"),
        recall=("recall@10_full", "mean"), dif_hib=("dif_vs_hibrido_vigente", "mean"),
        p_hib=("p_vs_hibrido_vigente", "max"), dif_als=("dif_vs_als", "mean"), p_als=("p_vs_als", "max"),
        frio=("hit@10_frio", "mean"), calido=("hit@10_calido", "mean"), cobertura=("cobertura", "mean"))
    pd.set_option("display.width", 250)
    print("\nModelos individuales:")
    print(res[~res.index.str.startswith("Híbrido")].round(4).to_string())
    print("\nHibridos, de mayor a menor NDCG@10:")
    print(res[res.index.str.startswith("Híbrido")].sort_values("ndcg", ascending=False).round(4).to_string())
    print(f"\n({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--verificar", action="store_true")
    a = ap.parse_args()
    main(a.seeds, a.verificar)
