"""Ablacion del Two-Tower sobre la configuracion final (seccion 4.6 de la
tesis; 2026-10-07).

Las pruebas del 3.8 (Tabla 3.8) son secuenciales: cada una se midio contra la
configuracion vigente en su momento. Esta ablacion parte de la configuracion
FINAL y saca un componente por vez, todas con la misma base, en validacion y
con tres semillas (test se sigue usando una sola vez).

Variantes:
  - final                      la configuracion de config_final.py
  - sin contenido              torre de item solo con el identificador
                               (content_source=None: sin resumen, genero,
                               autor ni editorial)
  - sin identificador          torre de item solo con resumen y genero
                               (use_id=False; ContentOnlyItemTower no usa
                               autor ni editorial)
  - sin resumen                el embedding del resumen se reemplaza por ceros:
                               la red de contenido solo ve el genero. No hay
                               flag para esto; se parchea load_content solo
                               durante esa variante
  - sin genero / sin autor / sin editorial / sin autor ni editorial
  - sin dropout de cold-start  cs_drop=0

Ademas del promedio por semilla guarda el NDCG@10 por lector, para el test de
Wilcoxon contra la configuracion final (mismas listas de candidatos con la
misma semilla) y para separar a los lectores con historial (ver 28).

Uso:  python experimentos/29_ablacion_two_tower.py            (~2,5 h)
      python experimentos/29_ablacion_two_tower.py --prueba   (1 epoca, sin evaluar ni guardar)
      python experimentos/29_ablacion_two_tower.py --solo sin_autor sin_editorial
      python experimentos/29_ablacion_two_tower.py --resumen  (tabla de la 4.6, segundos)
Salida: resultados/ablacion_two_tower.csv            (una fila por variante y semilla)
        resultados/ablacion_two_tower_por_lector.npz (NDCG@10 por lector)
        resultados/ablacion_two_tower_resumen.csv    (con --resumen)
"""

import argparse
import contextlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import src.models.two_tower as tt
from src.config_final import cargar_datos, crear_modelo, dir_resultados
from src.evaluation.evaluator import evaluate

SEEDS = [42, 1, 2]
VARIANTES = {
    "final": {},
    "sin_contenido": {"content_source": None, "use_genero": False, "use_autor": False,
                      "use_editorial": False},
    "sin_identificador": {"use_id": False, "use_autor": False, "use_editorial": False},
    "sin_resumen": {},  # ver resumen_en_ceros
    "sin_genero": {"use_genero": False},
    "sin_autor": {"use_autor": False},
    "sin_editorial": {"use_editorial": False},
    "sin_autor_ni_editorial": {"use_autor": False, "use_editorial": False},
    "sin_dropout_cold_start": {"cs_drop": 0.0},
}


@contextlib.contextmanager
def resumen_en_ceros(activo: bool):
    """Reemplaza el embedding del resumen por ceros mientras dura el bloque. El
    one-hot de genero se concatena despues (load_genero_onehot), asi que la
    red de contenido sigue viendo el genero."""
    if not activo:
        yield
        return
    original = tt.load_content

    def ceros(content_source, criticas_variant="final"):
        emb, idx = original(content_source, criticas_variant=criticas_variant)
        return np.zeros_like(emb), idx

    tt.load_content = ceros
    try:
        yield
    finally:
        tt.load_content = original


def main(solo: list[str] | None, prueba: bool) -> None:
    train, val, universo = cargar_datos(split="validation", comun=True)
    salida = dir_resultados() / "ablacion_two_tower.csv"
    salida_npz = dir_resultados() / "ablacion_two_tower_por_lector.npz"
    filas, por_lector = [], {}
    if salida.exists() and not prueba:
        # se retoma una corrida cortada: no se repiten las (variante, semilla) ya hechas
        filas = pd.read_csv(salida).to_dict("records")
        por_lector = dict(np.load(salida_npz)) if salida_npz.exists() else {}
    hechas = {(f["variante"], int(f["seed"])) for f in filas}

    for nombre, extra in VARIANTES.items():
        if solo and nombre not in solo:
            continue
        for seed in SEEDS[:1] if prueba else SEEDS:
            if (nombre, seed) in hechas:
                continue
            t0 = time.time()
            params = dict(extra, criticas_variant="tune")
            if prueba:
                params["epochs"] = 1
            with resumen_en_ceros(nombre == "sin_resumen"):
                modelo = crear_modelo("two_tower", seed=seed, **params)
                modelo.fit(train)
            if nombre == "sin_resumen":
                # 768 columnas del resumen en cero; el genero (despues) no
                c = modelo.content_embeddings
                assert not c[:, :768].any() and c[:, 768:].any(), "el parche del resumen no funciono"
            if prueba:
                lector = val["id_lector"].iloc[0]
                print(f"  {nombre:24s} ok: {len(modelo.rank_topk(lector, universo[:50], 10))} recomendados "
                      f"({time.time() - t0:.0f}s)", flush=True)
                break
            r = evaluate(modelo, val, universo, train=train, seed=seed)
            fila = {"variante": nombre, "seed": seed, **{m: r[m] for m in
                    ("ndcg@10", "recall@10", "hitrate@10_cold", "hitrate@10_warm")}}
            filas.append(fila)
            por_lector[f"{nombre}__{seed}"] = np.array(r["_ndcg_por_usuario"])
            pd.DataFrame(filas).to_csv(salida, index=False)
            np.savez(salida_npz, **por_lector)
            print(f"  {nombre:24s} seed={seed:2d}  ndcg@10={fila['ndcg@10']:.4f}  "
                  f"cold={fila['hitrate@10_cold']:.4f}  warm={fila['hitrate@10_warm']:.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    if not prueba:
        d = pd.DataFrame(filas)
        print("\n" + d.groupby("variante", sort=False).mean(numeric_only=True).drop(columns="seed")
              .round(4).to_string())
        print(f"\nGuardado en {salida}")


def resumir() -> pd.DataFrame:
    """Tabla de la seccion 4.6, a partir de lo que guardo main(): media de tres
    semillas, diferencia con la final, en cuantas semillas la variante queda
    por debajo, Wilcoxon por lector contra la final en cada semilla (mismas
    listas de candidatos) y NDCG@10 de los lectores con historial en
    train_tune (ver 28: a los lectores sin historial el Two-Tower les devuelve
    el orden de entrada, igual en todas las variantes)."""
    from scipy.stats import wilcoxon

    train, val, _ = cargar_datos(split="validation", comun=True)
    lectores = sorted(val["id_lector"].unique())  # orden del groupby del evaluador
    conocidos = set(train["id_lector"])
    con_hist = np.array([l in conocidos for l in lectores])
    d = pd.read_csv(dir_resultados() / "ablacion_two_tower.csv")
    nd = np.load(dir_resultados() / "ablacion_two_tower_por_lector.npz")
    base = d[d.variante == "final"].set_index("seed")
    filas = []
    for nombre in VARIANTES:
        v = d[d.variante == nombre].set_index("seed")
        fila = {"variante": nombre}
        for m in ("ndcg@10", "recall@10", "hitrate@10_cold", "hitrate@10_warm"):
            fila[m] = v[m].mean()
        fila["dif_ndcg"] = fila["ndcg@10"] - base["ndcg@10"].mean()
        fila["semillas_por_debajo"] = int((v["ndcg@10"] < base["ndcg@10"]).sum())
        hist, ps = [], []
        for s in SEEDS:
            x = nd[f"{nombre}__{s}"]
            hist.append(x[con_hist].mean())
            if nombre != "final":
                ps.append(wilcoxon(x, nd[f"final__{s}"]).pvalue)
        fila["ndcg@10_con_historial"] = float(np.mean(hist))
        fila["p_wilcoxon_max"] = max(ps) if ps else np.nan
        fila["semillas_p<0.05"] = int(sum(p < 0.05 for p in ps)) if ps else np.nan
        filas.append(fila)
    r = pd.DataFrame(filas)
    r["dif_ndcg_con_historial"] = r["ndcg@10_con_historial"] - r.loc[r.variante == "final", "ndcg@10_con_historial"].item()
    r.to_csv(dir_resultados() / "ablacion_two_tower_resumen.csv", index=False)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", nargs="*", choices=list(VARIANTES))
    ap.add_argument("--prueba", action="store_true")
    ap.add_argument("--resumen", action="store_true", help="solo arma la tabla de la 4.6")
    a = ap.parse_args()
    if a.resumen:
        print(resumir().round(4).to_string(index=False))
    else:
        main(a.solo, a.prueba)
