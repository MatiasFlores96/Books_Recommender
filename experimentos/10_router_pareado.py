"""Significancia del ROUTER contra sus dos componentes (2026-09-15).

Por que existe: la afirmacion central de la tesis -- que el router supera A LOS
DOS modelos que combina, con Wilcoxon por usuario -- se apoyaba en
`resultados/router_v5_comun.csv`, del 2026-09-09, que (a) lo genero un script
suelto que nunca quedo guardado, o sea que no era reproducible, y (b) tiene el
router con el bug de `epochs=5` en su Two-Tower interno.

Y no es solo actualizar numeros: entre aquella corrida y hoy el Two-Tower mejoro
MAS que el router (0.5950 -> 0.6080 contra 0.6116 -> 0.6177), asi que la ventaja
del router sobre el Two-Tower se achico de 0.0166 a 0.0097. En el archivo viejo
un seed ya no era significativo contra el Two-Tower (p=0.18); con un Two-Tower
mas fuerte pueden ser mas. Hay que medirlo, no suponerlo en ninguna direccion.

Tres preguntas, y ninguna se responde con el archivo viejo:

  1. El router, LE GANA A CF por usuario? (protocolo sampleado, 5 seeds)
  2. El router, LE GANA AL TWO-TOWER por usuario? -- la mas expuesta ahora
  3. Lo mismo bajo CATALOGO COMPLETO, donde hasta ahora no habia ningun test:
     la frase "gana bajo los dos protocolos" se apoyaba, en esa mitad, en un
     numero suelto sin significancia.

Ademas re-mide el CONTROL DE FUSION con el router ya corregido: fusionar los
percentiles de ambos modelos SIN mirar el segmento. Si la fusion empatara con la
conmutacion, la ganancia no vendria de conmutar sino de ensamblar, y habria que
decirlo asi. Es el control que convierte al router en un hallazgo.

Desde el 2026-11-08 el hibrido se construye con la config final
(crear_hibrido) y hay DOS controles, que lo descomponen en sus dos partes:
"fu" = fusion de percentiles en todos los libros, con el mismo peso de ALS que
el hibrido (sin conmutar), y "sw" = conmutacion pura con el mismo umbral (sin
fusionar en los libros con historial; el hibrido publicado hasta la v9).

Eficiencia: CF y el Two-Tower se entrenan UNA vez por seed y se le pasan al
router ya entrenados (para eso existen los parametros `cf`/`tt`), en vez de
dejar que los reentrene por dentro.

Uso:  python -u experimentos/10_router_pareado.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config_final import cargar_datos, crear_modelo, dir_resultados, crear_hibrido
from src.evaluation.evaluator import evaluate
from src.evaluation.metrics import ndcg_at_k, recall_at_k

SEEDS = [42, 1, 2, 3, 4]
K = 10
SALIDA = dir_resultados()


def _p(a, b):
    """Wilcoxon pareado; devuelve nan si no hay ninguna diferencia."""
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a, b):
        return float("nan")
    return float(wilcoxon(a, b).pvalue)


def protocolo_sampleado(train, test, universo):
    print("\n" + "=" * 78)
    print("A) PROTOCOLO SAMPLEADO -- router vs sus componentes, Wilcoxon POR USUARIO\n",
          flush=True)
    filas = []
    for seed in SEEDS:
        t0 = time.time()
        cf = crear_modelo("cf_classic", seed=seed)
        cf.fit(train)
        tt = crear_modelo("two_tower", seed=seed)
        tt.fit(train)
        # submodelos ya entrenados -> el router no los reentrena
        ro = crear_hibrido(cf, tt, seed=seed)
        ro.fit(train)
        fu = crear_hibrido(cf, tt, seed=seed, modo="fusion")
        fu.fit(train)
        sw = crear_hibrido(cf, tt, seed=seed, modo="switch")
        sw.fit(train)

        r = {n: evaluate(m, test, universo, train=train, seed=seed, k=K)
             for n, m in [("cf", cf), ("tt", tt), ("ro", ro), ("fu", fu), ("sw", sw)]}
        nd = {n: np.array(v["_ndcg_por_usuario"]) for n, v in r.items()}
        rc = {n: np.array(v["_recall_por_usuario"]) for n, v in r.items()}

        fila = {"seed": seed}
        for n in ("cf", "tt", "ro", "fu", "sw"):
            fila["ndcg_" + n] = nd[n].mean()
            fila["recall_" + n] = rc[n].mean()
            fila["hit_cold_" + n] = r[n].get("hitrate@10_cold", np.nan)
            fila["hit_warm_" + n] = r[n].get("hitrate@10_warm", np.nan)
        fila["p_ndcg_ro_vs_cf"] = _p(nd["ro"], nd["cf"])
        fila["p_ndcg_ro_vs_tt"] = _p(nd["ro"], nd["tt"])
        fila["p_recall_ro_vs_cf"] = _p(rc["ro"], rc["cf"])
        fila["p_recall_ro_vs_tt"] = _p(rc["ro"], rc["tt"])
        fila["p_ndcg_fu_vs_cf"] = _p(nd["fu"], nd["cf"])
        fila["p_ndcg_ro_vs_fu"] = _p(nd["ro"], nd["fu"])
        fila["p_ndcg_ro_vs_sw"] = _p(nd["ro"], nd["sw"])
        filas.append(fila)

        print("  seed {:<3d} CF={:.4f} TT={:.4f} ROUTER={:.4f} (fusion={:.4f}, conmutacion pura={:.4f})".format(
            seed, fila["ndcg_cf"], fila["ndcg_tt"], fila["ndcg_ro"], fila["ndcg_fu"], fila["ndcg_sw"]), flush=True)
        print("          p(ro>cf)={:.3g}  p(ro>tt)={:.3g}  |  control fusion vs cf: "
              "{:+.4f} (p={:.3g})  ({:.0f}s)".format(
                  fila["p_ndcg_ro_vs_cf"], fila["p_ndcg_ro_vs_tt"],
                  fila["ndcg_fu"] - fila["ndcg_cf"], fila["p_ndcg_fu_vs_cf"],
                  time.time() - t0), flush=True)
        pd.DataFrame(filas).to_csv(SALIDA / "router_pareado_sampleado.csv", index=False)

    d = pd.DataFrame(filas)
    print("\n  --- resumen ({} seeds) ---".format(len(d)))
    for n, etq in [("cf", "CF clasico"), ("tt", "Two-Tower"), ("ro", "ROUTER"), ("fu", "fusion (control)"),
                   ("sw", "conmutacion pura")]:
        print("    {:18s} ndcg={:.4f} +/- {:.4f}   recall={:.4f}".format(
            etq, d["ndcg_" + n].mean(), d["ndcg_" + n].std(), d["recall_" + n].mean()))
    print("\n    ROUTER vs CF        ndcg {:+.4f}, significativo en {}/{} seeds".format(
        (d.ndcg_ro - d.ndcg_cf).mean(), (d.p_ndcg_ro_vs_cf < 0.05).sum(), len(d)))
    print("    ROUTER vs Two-Tower ndcg {:+.4f}, significativo en {}/{} seeds".format(
        (d.ndcg_ro - d.ndcg_tt).mean(), (d.p_ndcg_ro_vs_tt < 0.05).sum(), len(d)))
    print("    ROUTER vs CF        recall {:+.4f}, significativo en {}/{} seeds".format(
        (d.recall_ro - d.recall_cf).mean(), (d.p_recall_ro_vs_cf < 0.05).sum(), len(d)))
    print("    ROUTER vs Two-Tower recall {:+.4f}, significativo en {}/{} seeds".format(
        (d.recall_ro - d.recall_tt).mean(), (d.p_recall_ro_vs_tt < 0.05).sum(), len(d)))
    print("\n    CONTROL: fusion vs CF ndcg {:+.4f} -> {}".format(
        (d.ndcg_fu - d.ndcg_cf).mean(),
        "la fusion NO le gana a CF: la ganancia viene de CONMUTAR"
        if (d.ndcg_fu - d.ndcg_cf).mean() <= 0 else "OJO: la fusion tambien le gana, revisar la atribucion"))
    return d


def top_k_full(modelo, usuarios, catalogo, historial, k):
    salida = {}
    for i, lector in enumerate(usuarios):
        ya = historial.get(lector, set())
        cand = [b for b in catalogo if b not in ya] if ya else list(catalogo)
        salida[lector] = modelo.rank_topk(lector, cand, k)
        if (i + 1) % 300 == 0:
            print("        {}/{}".format(i + 1, len(usuarios)), flush=True)
    return salida


def protocolo_full(train, test, universo, seed=42):
    print("\n" + "=" * 78)
    print("B) CATALOGO COMPLETO ({:,} items) -- Wilcoxon POR USUARIO, seed {}\n".format(
        len(universo), seed), flush=True)
    usuarios = sorted(test["id_lector"].unique())
    historial = train.groupby("id_lector")["id_libro"].apply(set).to_dict()
    relevantes = test.groupby("id_lector")["id_libro"].apply(set).to_dict()
    rel_rating = {l: dict(zip(g["id_libro"], g["rating"])) for l, g in test.groupby("id_lector")}
    catalogo = list(universo)

    cf = crear_modelo("cf_classic", seed=seed)
    cf.fit(train)
    tt = crear_modelo("two_tower", seed=seed)
    tt.fit(train)
    ro = crear_hibrido(cf, tt, seed=seed)
    ro.fit(train)
    sw = crear_hibrido(cf, tt, seed=seed, modo="switch")
    sw.fit(train)

    nd, rc = {}, {}
    for nombre, modelo in [("cf", cf), ("tt", tt), ("ro", ro), ("sw", sw)]:
        t0 = time.time()
        print("    [{}]".format(nombre), flush=True)
        rec = top_k_full(modelo, usuarios, catalogo, historial, K)
        nd[nombre] = np.array([ndcg_at_k(rel_rating[u], rec[u], K) for u in usuarios])
        rc[nombre] = np.array([recall_at_k(relevantes[u], rec[u], K) for u in usuarios])
        print("      ndcg={:.4f} recall={:.4f}  ({:.0f}s)".format(
            nd[nombre].mean(), rc[nombre].mean(), time.time() - t0), flush=True)

    fila = {"seed": seed}
    for n in ("cf", "tt", "ro", "sw"):
        fila["ndcg_" + n] = nd[n].mean()
        fila["recall_" + n] = rc[n].mean()
    fila["p_ndcg_ro_vs_sw"] = _p(nd["ro"], nd["sw"])
    fila["p_ndcg_ro_vs_cf"] = _p(nd["ro"], nd["cf"])
    fila["p_ndcg_ro_vs_tt"] = _p(nd["ro"], nd["tt"])
    fila["p_ndcg_cf_vs_tt"] = _p(nd["cf"], nd["tt"])
    fila["p_recall_ro_vs_cf"] = _p(rc["ro"], rc["cf"])

    print("\n  --- catalogo completo ---")
    print("    CF={:.4f}  Two-Tower={:.4f}  ROUTER={:.4f}".format(
        fila["ndcg_cf"], fila["ndcg_tt"], fila["ndcg_ro"]))
    print("    ROUTER vs CF        p={:.3g}  {}".format(
        fila["p_ndcg_ro_vs_cf"], "SIGNIFICATIVO" if fila["p_ndcg_ro_vs_cf"] < 0.05 else "no significativo"))
    print("    ROUTER vs Two-Tower p={:.3g}  {}".format(
        fila["p_ndcg_ro_vs_tt"], "SIGNIFICATIVO" if fila["p_ndcg_ro_vs_tt"] < 0.05 else "no significativo"))
    print("    CF vs Two-Tower     p={:.3g}  {}  <- la inversion de H1".format(
        fila["p_ndcg_cf_vs_tt"], "SIGNIFICATIVA" if fila["p_ndcg_cf_vs_tt"] < 0.05 else "NO significativa"))
    pd.DataFrame([fila]).to_csv(SALIDA / "router_pareado_full.csv", index=False)
    return fila


def main():
    train, test, universo = cargar_datos(split="test", comun=True)
    print("PROTOCOLO COMUN -- train={:,} test={:,} universo={:,}".format(
        len(train), len(test), len(universo)), flush=True)
    SALIDA.mkdir(exist_ok=True)
    protocolo_sampleado(train, test, universo)
    protocolo_full(train, test, universo)
    print("\nGuardado en {}/router_pareado_*.csv".format(SALIDA))


if __name__ == "__main__":
    main()
