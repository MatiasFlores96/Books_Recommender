"""NDCG@10 de validacion separado en lectores con y sin historial (seccion 4.2
de la tesis; 2026-10-01).

En validacion, el 36,5% de los lectores no tiene interacciones en train_tune
(en test, el 1,6%). Todos los modelos personalizados devuelven los candidatos
en su orden de entrada ante un lector que no vieron, y el evaluador los
baraja: para esos lectores, la lista es aleatoria. Por eso Popularidad queda
primera en la tabla de validacion y los valores absolutos no se comparan con
los de test.

Para una semilla dada, ese orden de entrada es el mismo para todos los modelos
que lo usan, asi que los lectores sin historial les aportan a todos el mismo
valor R(seed). Con la media A de tabla_maestra_validation.csv, la media en los
lectores con historial sale exacta, sin re-entrenar nada:

    W = (A - f * R) / (1 - f),   f = fraccion de lectores sin historial

R se calcula reconstruyendo las listas de candidatos del evaluador. ALS se
evalua ademas directo, para verificar la formula. Aleatorio, Popularidad y
content-based no devuelven el orden de entrada (el content-based le da a todos
los candidatos el mismo puntaje y argsort los reordena): se evaluan directo.

Tambien calcula:
  - la composicion de lectores por historial en ambas particiones;
  - el hit@10 frio que producen los lectores sin historial en los modelos sin
    contenido (0.0114 en validacion, 0.0017 en test).

Se descarto estimar la brecha aplicando a la composicion de validacion el NDCG
por segmento de historial medido en test: el segmento sin historial de test
tiene 14 lectores, y para Popularidad el cociente salia sin sentido (-390%).
La separacion directa de arriba lo reemplaza.

Uso:  python experimentos/28_validacion_por_lector.py
      (~30 min: la evaluacion directa de cuatro modelos con tres semillas)
Salida: resultados/validacion_por_lector.csv     (una fila por modelo)
        resultados/validacion_composicion.csv    (composicion de lectores)
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config_final import cargar_datos, crear_modelo, dir_resultados
from src.evaluation.evaluator import evaluate
from src.evaluation.metrics import ndcg_at_k

SEEDS = [42, 1, 2]  # las de 01_tabla_maestra.py --seeds 3
DIRECTOS = [("Aleatorio", "aleatorio", False), ("Popularidad", "popularity", False),
            ("Content-based (resumen)", "content_based", False), ("CF clasico", "cf_classic", True)]
SEGMENTOS = ["0", "1-5", "6-20", "21-100", "101+"]


class SoloRanking:
    """Delega el ordenamiento y saltea la prediccion de puntuaciones, que este
    analisis no usa (evaluate() la calcula siempre, fila por fila). El NDCG@10
    no cambia. (2026-11-06)"""

    def __init__(self, modelo):
        self.modelo = modelo

    def rank_topk(self, *args, **kwargs):
        return self.modelo.rank_topk(*args, **kwargs)

    def predict_rating(self, *args):
        return 0.0


def ndcg_orden_de_entrada(train, val, universo, lectores_frios, seed, k=10):
    """NDCG@k medio de los lectores sin historial cuando la lista queda en el
    orden de entrada. Reproduce la construccion de candidatos del evaluador."""
    univ = np.array(universo)
    vals = []
    for id_lector, g in val.groupby("id_lector"):
        if id_lector not in lectores_frios:
            continue
        h = hashlib.blake2b(str(id_lector).encode(), digest_size=8).digest()
        rng = np.random.default_rng([seed, int.from_bytes(h, "big")])
        positivos = dict(zip(g["id_libro"], g["rating"]))
        # sin historial: solo se excluyen sus positivos
        pool = np.setdiff1d(univ, list(positivos))
        negativos = rng.choice(pool, size=min(100, len(pool)), replace=False)
        candidatos = sorted(set(positivos) | set(negativos))
        rng.shuffle(candidatos)
        vals.append(ndcg_at_k(positivos, candidatos, k))
    return float(np.mean(vals))


def segmentos(train, ev):
    n_hist = train.groupby("id_lector").size()
    h = pd.Series(ev["id_lector"].unique()).map(n_hist).fillna(0)
    seg = pd.cut(h, [-1, 0, 5, 20, 100, np.inf], labels=SEGMENTOS)
    return seg.value_counts(normalize=True).reindex(SEGMENTOS), h.median(), ev.groupby("id_lector").size().median()


def main():
    train, val, universo = cargar_datos(split="validation", comun=True)
    train_t, test_t, _ = cargar_datos(split="test", comun=True)
    lectores = sorted(val["id_lector"].unique())  # orden del groupby del evaluador
    con_hist = set(train["id_lector"].unique())
    frio = np.array([l not in con_hist for l in lectores])
    f = frio.mean()
    print(f"Validacion: {len(lectores)} lectores, {frio.sum()} sin historial ({f:.1%})")

    R = np.array([ndcg_orden_de_entrada(train, val, universo, set(np.array(lectores)[frio]), s)
                  for s in SEEDS])
    print(f"NDCG@10 de los lectores sin historial en orden de entrada: {R.round(4)} (media {R.mean():.4f})")

    directos = {}
    for etiqueta, clave, tiene_seed in DIRECTOS:
        modelo, res = None, []
        for seed in SEEDS:
            if tiene_seed or modelo is None:
                extra = {"criticas_variant": "tune"} if clave == "content_based" else {}
                modelo = crear_modelo(clave, seed=seed, **extra)
                modelo.fit(train)
            nd = np.array(evaluate(SoloRanking(modelo), val, universo, train=train, seed=seed)["_ndcg_por_usuario"])
            res.append((nd.mean(), nd[frio].mean(), nd[~frio].mean()))
        directos[etiqueta] = np.mean(res, axis=0)
        print(f"  directo {etiqueta:24s} todos {directos[etiqueta][0]:.4f}  "
              f"sin historial {directos[etiqueta][1]:.4f}  con historial {directos[etiqueta][2]:.4f}")

    v = pd.read_csv(dir_resultados() / "tabla_maestra_validation.csv").set_index("modelo")
    t = pd.read_csv(dir_resultados() / "tabla_maestra.csv").set_index("modelo")
    filas = []
    for m in v.index:
        a = v.loc[m, "ndcg@10"]
        if m in directos and m != "CF clasico":
            _, sin, con = directos[m]
        else:
            sin, con = R.mean(), (a - f * R.mean()) / (1 - f)
        filas.append({"modelo": m, "ndcg_val": a, "ndcg_val_con_historial": con,
                      "ndcg_val_sin_historial": sin, "ndcg_test": t.loc[m, "ndcg@10"]})
    d = pd.DataFrame(filas)
    for c in ("ndcg_val", "ndcg_val_con_historial", "ndcg_test"):
        d["puesto_" + c.removeprefix("ndcg_")] = d[c].rank(ascending=False, method="min").astype(int)
    als = d.set_index("modelo").loc["CF clasico", "ndcg_val_con_historial"]
    print(f"\nVerificacion ALS con historial: directo {directos['CF clasico'][2]:.6f}, formula {als:.6f}")
    assert abs(directos["CF clasico"][2] - als) < 1e-9, "la formula no reproduce la evaluacion directa"
    print(d.round(4).to_string(index=False))
    d.to_csv(dir_resultados() / "validacion_por_lector.csv", index=False)

    # composicion de lectores y brecha que explica
    sv, hv, pv = segmentos(train, val)
    st, ht, pt = segmentos(train_t, test_t)
    comp = [{"fila": f"lectores {s}", "validacion": sv[s], "test": st[s]} for s in SEGMENTOS]
    comp += [{"fila": "historial mediano del lector", "validacion": hv, "test": ht},
             {"fila": "interacciones de evaluacion por lector (mediana)", "validacion": pv, "test": pt}]
    libros_v, libros_t = set(train["id_libro"]), set(train_t["id_libro"])
    comp.append({"fila": "interacciones sobre libros sin historial",
                 "validacion": (~val["id_libro"].isin(libros_v)).mean(),
                 "test": (~test_t["id_libro"].isin(libros_t)).mean()})
    # hit@10 frio de los modelos sin contenido: lo producen los lectores sin
    # historial, que esos modelos ordenan al azar
    vv = val.assign(libro_frio=~val["id_libro"].isin(libros_v))
    esperado_hit = sum(g.libro_frio.sum() * min(1.0, 10 / (len(g) + 100))
                       for l, g in vv.groupby("id_lector") if l not in con_hist)
    comp.append({"fila": "hit@10 frio esperado por los lectores sin historial (modelos sin contenido)",
                 "validacion": esperado_hit / vv.libro_frio.sum(), "test": np.nan})
    comp.append({"fila": "hit@10 frio observado de ALS",
                 "validacion": v.loc["CF clasico", "hitrate@10_cold"],
                 "test": t.loc["CF clasico", "hitrate@10_cold"]})
    c = pd.DataFrame(comp)
    print("\n" + c.round(4).to_string(index=False))
    c.to_csv(dir_resultados() / "validacion_composicion.csv", index=False)


if __name__ == "__main__":
    main()
