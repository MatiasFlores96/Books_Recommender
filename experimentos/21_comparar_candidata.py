"""Compara dos versiones de los resultados, lado a lado (2026-09-21).

Se escribio para decidir la tabla v8: las dos configuraciones que ganaron 3/3
en validacion en el experimento 20 (Two-Tower con l2=1e-5, content-based
rankeando por similitud al perfil) se corrieron como variante
(CONFIG_VARIANTE, ver src/config_final.py) sin pisar lo publicado, se
compararon con este script y se adoptaron. La tabla v7 quedo archivada en
resultados/historico/v7/.

Por defecto compara esa v7 (antes) con resultados/ (ahora). Recordatorio de
metodo: la adopcion se decide en VALIDACION; test muestra cuanto cambian las
tablas, no si se adopta.

Uso:  python experimentos/21_comparar_candidata.py [--antes historico/v7] [--despues .]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from scipy.stats import spearmanr

from src.config_final import RESULTADOS_DIR

METRICAS = ["ndcg@10", "recall@10", "hitrate@10_cold", "hitrate@10_warm"]
LINEA = "=" * 78


def leer(ruta: Path):
    if not ruta.exists():
        print(f"  (falta {ruta.relative_to(RESULTADOS_DIR.parent)})")
        return None
    return pd.read_csv(ruta)


def tabla(nombre, titulo, antes_dir, despues_dir):
    print(f"\n{LINEA}\n{titulo}\n{LINEA}")
    antes, despues = leer(antes_dir / nombre), leer(despues_dir / nombre)
    if antes is None or despues is None:
        return None, None
    print(f"  {'modelo':26s} {'metrica':16s} {'antes':>18s} {'despues':>18s} {'delta':>8s}")
    for _, d in despues.iterrows():
        a = antes[antes["modelo"] == d["modelo"]]
        if a.empty:
            continue
        a = a.iloc[0]
        if all(abs(d[m] - a[m]) < 1e-12 for m in METRICAS):
            continue   # fila que no cambio
        for m in METRICAS:
            print(f"  {d['modelo']:26s} {m:16s} "
                  f"{a[m]:.4f} +/- {a[m + '_sd']:.4f}  {d[m]:.4f} +/- {d[m + '_sd']:.4f} "
                  f"{d[m] - a[m]:+.4f}")
    return antes, despues


def ranking_de_modelos(antes_test, despues_test, antes_val, despues_val):
    """Spearman validacion-vs-test del orden de los 9 modelos por NDCG@10,
    antes y despues -- sobre todos los modelos, como el 0,750 publicado
    (verificado: con los CSV de la v7 da exactamente 0,750)."""
    if any(x is None for x in (antes_test, despues_test, antes_val, despues_val)):
        return
    print(f"\n{LINEA}\nORDEN DE MODELOS POR NDCG@10 (test) y acuerdo con validacion\n{LINEA}")
    for nombre, t, v in [("antes", antes_test, antes_val), ("despues", despues_test, despues_val)]:
        t = t.set_index("modelo")["ndcg@10"]
        v = v.set_index("modelo")["ndcg@10"]
        comunes = [m for m in t.index if m in v.index]
        rho = spearmanr(t[comunes], v[comunes]).statistic
        orden = " > ".join(t.sort_values(ascending=False).index)
        print(f"  {nombre:8s} Spearman val-test {rho:.3f} | {orden}")


def h1(antes_dir, despues_dir):
    print(f"\n{LINEA}\nH1 (10 seeds): Two-Tower vs CF, Wilcoxon por usuario\n{LINEA}")
    for nombre, base in [("antes", antes_dir), ("despues", despues_dir)]:
        d = leer(base / "multiseed_v5_comun.csv")
        if d is None:
            continue
        print(f"  {nombre:8s} NDCG CF {d.ndcg_cf.mean():.4f} TT {d.ndcg_tt.mean():.4f} "
              f"({(d.ndcg_tt - d.ndcg_cf).mean():+.4f}, TT gana {(d.ndcg_tt > d.ndcg_cf).sum()}/{len(d)}, "
              f"Wilcoxon p<0,05 en {(d.wilcoxon_p < 0.05).sum()}/{len(d)}) | "
              f"Recall {(d.recall_tt - d.recall_cf).mean():+.4f} "
              f"(p<0,05 en {(d.wilcoxon_recall_p < 0.05).sum()}/{len(d)}) | "
              f"hit frio TT {d.hit_cold_tt.mean():.4f} vs CF {d.hit_cold_cf.mean():.4f} "
              f"({d.hit_cold_tt.mean() / max(d.hit_cold_cf.mean(), 1e-12):.0f}x)")


def router(antes_dir, despues_dir):
    print(f"\n{LINEA}\nROUTER pareado (5 seeds, sampleado) y catalogo completo (seed 42)\n{LINEA}")
    for nombre, base in [("antes", antes_dir), ("despues", despues_dir)]:
        s = leer(base / "router_pareado_sampleado.csv")
        if s is not None:
            print(f"  {nombre:8s} NDCG CF {s.ndcg_cf.mean():.4f} TT {s.ndcg_tt.mean():.4f} "
                  f"ROUTER {s.ndcg_ro.mean():.4f} fusion {s.ndcg_fu.mean():.4f} | "
                  f"RO-CF {(s.ndcg_ro - s.ndcg_cf).mean():+.4f} (p<0,05 en "
                  f"{(s.p_ndcg_ro_vs_cf < 0.05).sum()}/{len(s)}) | "
                  f"RO-TT {(s.ndcg_ro - s.ndcg_tt).mean():+.4f} (p<0,05 en "
                  f"{(s.p_ndcg_ro_vs_tt < 0.05).sum()}/{len(s)}) | "
                  f"hit frio RO {s.hit_cold_ro.mean():.4f} TT {s.hit_cold_tt.mean():.4f}")
        f = leer(base / "router_pareado_full.csv")
        if f is not None:
            r = f.iloc[0]
            print(f"  {'':8s} catalogo completo: RO vs CF p={r.p_ndcg_ro_vs_cf:.3g}, "
                  f"RO vs TT p={r.p_ndcg_ro_vs_tt:.3g}, CF vs TT p={r.p_ndcg_cf_vs_tt:.3g} | "
                  f"recall RO {r.recall_ro:.4f} TT {r.recall_tt:.4f} CF {r.recall_cf:.4f}")


def main(antes: str, despues: str):
    antes_dir, despues_dir = RESULTADOS_DIR / antes, RESULTADOS_DIR / despues
    print(f"ANTES:   {antes_dir}\nDESPUES: {despues_dir}")
    at, dt = tabla("tabla_maestra.csv", "TABLA MAESTRA -- test (5 seeds)", antes_dir, despues_dir)
    av, dv = tabla("tabla_maestra_validation.csv", "TABLA MAESTRA -- validacion (3 seeds)",
                   antes_dir, despues_dir)
    ranking_de_modelos(at, dt, av, dv)
    h1(antes_dir, despues_dir)
    router(antes_dir, despues_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--antes", default="historico/v7", help="relativo a resultados/")
    ap.add_argument("--despues", default=".", help="relativo a resultados/")
    a = ap.parse_args()
    main(a.antes, a.despues)
