"""Intervalos de confianza + cold-start de LECTOR (2026-09-16).

Dos preguntas que el capitulo todavia no responde, en un solo script porque
comparten el entrenamiento de los modelos.

--- (A) INTERVALOS DE CONFIANZA POR BOOTSTRAP ---

Hoy todo se reporta con p-valores: "significativo en 9/10 seeds". Un p-valor
dice si la diferencia es distinguible de cero, pero no CUANTO vale ni con cuanta
incertidumbre. Poder escribir "+0.033 [0.028, 0.038]" es mas informativo y es
hacia donde va la practica del campo.

Y blinda justo en el punto debil: si el intervalo del router contra el Two-Tower
incluye el cero, conviene decirlo uno mismo antes de que lo pregunten. El
bootstrap se hace sobre USUARIOS (se remuestrean los 878 lectores de test con
reposicion), que es la unidad de observacion independiente -- remuestrear filas
romperia la dependencia entre las interacciones de un mismo lector.

--- (B) COLD-START DE LECTOR ---

Toda la tesis mide cold-start de ITEM (H2). El de LECTOR nunca se midio: quedo
anotado como limitacion. Aca se segmentan los lectores de test por cuantas
interacciones tienen en train y se mira como le va a cada modelo en cada
segmento. Es el espejo de la curva de temperatura por item que motivo el router.

Si ningun modelo resuelve el lector nuevo, eso es un limite honesto y bien
medido del trabajo -- mejor que una nota al pie sin numeros. Y si alguno se
defiende mejor, es una observacion nueva.

Uso:  python -u experimentos/13_intervalos_y_segmentos.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import cargar_datos, crear_modelo
from src.evaluation.evaluator import evaluate
from src.models.router import RouterRecommender

SEED = 42
N_BOOTSTRAP = 10000
SALIDA = Path(__file__).resolve().parents[1] / "resultados"
# cortes de historial en train, en interacciones por lector
SEGMENTOS = [(0, 0), (1, 5), (6, 20), (21, 100), (101, 10**9)]


def ic_bootstrap(a, b, n=N_BOOTSTRAP, seed=0):
    """IC del 95% para la diferencia de medias a-b, remuestreando USUARIOS."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    difs = (a[idx] - b[idx]).mean(axis=1)
    return float(np.mean(a - b)), float(np.percentile(difs, 2.5)), float(np.percentile(difs, 97.5))


def main():
    train, test, universo = cargar_datos(split="test", comun=True)
    print("PROTOCOLO COMUN -- train={:,} test={:,}\n".format(len(train), len(test)), flush=True)

    t0 = time.time()
    cf = crear_modelo("cf_classic", seed=SEED)
    cf.fit(train)
    tt = crear_modelo("two_tower", seed=SEED)
    tt.fit(train)
    ro = RouterRecommender(umbral=10, seed=SEED, cf=cf, tt=tt)
    ro.fit(train)
    pop = crear_modelo("popularity", seed=SEED)
    pop.fit(train)
    print("modelos entrenados ({:.0f}s)\n".format(time.time() - t0), flush=True)

    modelos = [("Popularidad", pop), ("CF clasico", cf), ("Two-Tower", tt), ("ROUTER", ro)]
    res = {}
    for nombre, m in modelos:
        t1 = time.time()
        res[nombre] = evaluate(m, test, universo, train=train, seed=SEED)
        print("  {:14s} ndcg={:.4f} recall={:.4f}  ({:.0f}s)".format(
            nombre, res[nombre]["ndcg@10"], res[nombre]["recall@10"], time.time() - t1), flush=True)

    # el orden de _ndcg_por_usuario es el del groupby de test, identico entre modelos
    usuarios = sorted(test["id_lector"].unique())
    nd = {n: np.array(v["_ndcg_por_usuario"]) for n, v in res.items()}
    rc = {n: np.array(v["_recall_por_usuario"]) for n, v in res.items()}
    assert all(len(v) == len(usuarios) for v in nd.values()), "desalineacion por usuario"

    # ---------------- (A) intervalos de confianza ----------------
    print("\n" + "=" * 78)
    print("A) INTERVALOS DE CONFIANZA AL 95% (bootstrap sobre {} usuarios, {:,} remuestreos)\n".format(
        len(usuarios), N_BOOTSTRAP), flush=True)
    comparaciones = [
        ("Two-Tower", "CF clasico"),
        ("ROUTER", "CF clasico"),
        ("ROUTER", "Two-Tower"),
        ("CF clasico", "Popularidad"),
        ("Two-Tower", "Popularidad"),
    ]
    filas = []
    print("  {:28s} {:>22s}   {:>22s}".format("comparacion", "NDCG@10 [IC 95%]", "Recall@10 [IC 95%]"))
    for a, b in comparaciones:
        dn, ln, hn = ic_bootstrap(nd[a], nd[b], seed=1)
        dr, lr, hr = ic_bootstrap(rc[a], rc[b], seed=2)
        cruza_n = ln <= 0 <= hn
        cruza_r = lr <= 0 <= hr
        print("  {:28s} {:+.4f} [{:+.4f},{:+.4f}]{}  {:+.4f} [{:+.4f},{:+.4f}]{}".format(
            "{} - {}".format(a, b), dn, ln, hn, " *" if cruza_n else "  ",
            dr, lr, hr, " *" if cruza_r else ""))
        filas.append({"a": a, "b": b, "ndcg_dif": dn, "ndcg_ic_bajo": ln, "ndcg_ic_alto": hn,
                      "ndcg_cruza_cero": cruza_n, "recall_dif": dr, "recall_ic_bajo": lr,
                      "recall_ic_alto": hr, "recall_cruza_cero": cruza_r})
    print("\n  (*) el intervalo INCLUYE el cero: la diferencia no es distinguible de cero")
    pd.DataFrame(filas).to_csv(SALIDA / "intervalos_confianza.csv", index=False)

    # ---------------- (B) cold-start de lector ----------------
    print("\n" + "=" * 78)
    print("B) COLD-START DE LECTOR -- NDCG@10 por historial del lector en train\n", flush=True)
    hist = train.groupby("id_lector").size()
    h = np.array([hist.get(u, 0) for u in usuarios])

    filas_seg = []
    print("  {:16s} {:>7s} {:>11s} {:>11s} {:>11s} {:>11s}".format(
        "historial", "n", "Popularidad", "CF", "Two-Tower", "ROUTER"))
    for lo, hi in SEGMENTOS:
        mask = (h >= lo) & (h <= hi)
        if not mask.any():
            continue
        etq = "{}+".format(lo) if hi >= 10**9 else ("{}".format(lo) if lo == hi else "{}-{}".format(lo, hi))
        fila = {"segmento": etq, "n_usuarios": int(mask.sum())}
        for n, _ in modelos:
            fila[n] = float(nd[n][mask].mean())
        filas_seg.append(fila)
        print("  {:16s} {:7d} {:11.4f} {:11.4f} {:11.4f} {:11.4f}".format(
            etq, int(mask.sum()), fila["Popularidad"], fila["CF clasico"],
            fila["Two-Tower"], fila["ROUTER"]))
    pd.DataFrame(filas_seg).to_csv(SALIDA / "cold_start_lector.csv", index=False)

    d = pd.DataFrame(filas_seg)
    if len(d) > 1:
        primero, ultimo = d.iloc[0], d.iloc[-1]
        print("\n  Del segmento mas frio ({}) al mas caliente ({}):".format(
            primero["segmento"], ultimo["segmento"]))
        for n, _ in modelos:
            print("    {:14s} {:.4f} -> {:.4f}  ({:+.4f})".format(
                n, primero[n], ultimo[n], ultimo[n] - primero[n]))
        ganador_frio = max(modelos, key=lambda m: primero[m[0]])[0]
        print("\n  Mejor modelo en el segmento mas frio de LECTOR: {}".format(ganador_frio))
        print("  (recordar: la ventaja del Two-Tower esta medida en cold-start de ITEM;")
        print("   este es el eje ortogonal, y el capitulo no lo tenia reportado)")
    print("\nGuardado en {}/intervalos_confianza.csv y cold_start_lector.csv".format(SALIDA))


if __name__ == "__main__":
    main()
