"""Alcanza una regla por autor? Content-based con atributos y acierto en libros
sin historial segun el autor (seccion 4.6 de la tesis; 2026-11-06).

Por que existe: la ablacion (experimentos 29 y 33) muestra que el acierto del
Two-Tower en libros sin historial sale sobre todo del autor y la editorial,
pero ningun baseline usa el autor (el content-based solo usa el resumen). La
pregunta esperable del jurado: una regla simple tipo "novedades de autores que
el lector ya leyo", o un content-based con los mismos atributos que la torre
del libro, alcanzan al Two-Tower? En test, el 26,3% de las interacciones con
libros sin historial son de un autor que el lector ya leyo (resultados.md,
2026-11-06), asi que el resultado no es obvio.

Tres partes:

  A) VALIDACION (train_tune -> validation, semillas 42, 1 y 2; no mira test):
     - content-based con autor, editorial y genero en el vector del libro
       (`pesos_atributos` en content_based.py): pesos elegidos con un barrido
       por coordenadas sobre una grilla logaritmica, criterio NDCG@10 medio de
       las tres semillas (seccion 3.8). El barrido reusa los bloques del
       puntaje de cada lector (`_bloques`) y al final el elegido se re-evalua
       con la clase real (control: tiene que dar exactamente lo mismo);
     - regla por autor (regla_atributos.py): se elige entre tres variantes
       (autor; autor y editorial; autor, editorial y genero). No tiene
       parametros que ajustar;
     - hibrido conmutado ALS + content-based con atributos: umbral elegido
       entre los mismos valores de la Tabla 3.5 (ALS entrenado por semilla).
  B) TEST, NEGATIVOS MUESTREADOS, cinco semillas: ALS, Two-Tower, hibrido
     conmutado, content-based, content-based con atributos, su hibrido con
     ALS, regla y Popularidad, todos sobre exactamente los mismos candidatos.
     Mismo orden de
     entrenamiento que el experimento 10 (en cada semilla, ALS y despues el
     Two-Tower; ningun Two-Tower antes), asi que ALS, el Two-Tower y el hibrido
     tienen que reproducir resultados/router_pareado_sampleado.csv (control).
  C) TEST, CATALOGO COMPLETO, semilla 42, con los modelos de esa semilla (el
     Two-Tower es el mismo que el del experimento 31: control contra
     resultados/catalogo_completo_por_modelo.csv).

En B y C, el acierto en libros sin historial se separa en tres grupos:
  - autor leido: el lector tiene en el entrenamiento algun libro de ese autor;
  - autor conocido, no leido: el autor aparece en el entrenamiento, pero no en
    el historial de ese lector;
  - autor desconocido: ningun libro del autor aparece en el entrenamiento.
Los libros con historial se separan en autor leido / no leido.

Uso:  python -u experimentos/36_autor_y_contenido.py
Salidas (resultados/):
  autor_contenido_validacion.csv     barrido y variantes, por semilla
  autor_contenido_test.csv           metricas por modelo, protocolo y semilla
  autor_contenido_grupos.csv         acierto por grupo de autor
  autor_contenido_pareado.csv        Wilcoxon por lector entre pares de modelos
  autor_contenido_bootstrap.csv      IC 95% de diferencias de acierto por grupo
  autor_contenido_por_item.parquet   acierto por interaccion (para re-segmentar)
  autor_contenido_por_lector.parquet NDCG@10 y Recall@10 por lector (para testear
                                     cualquier par sin volver a correr)
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config_final import CONFIG_FINAL, cargar_datos, crear_modelo, dir_resultados, crear_hibrido
from src.evaluation.evaluator import evaluate
from src.evaluation.metrics import ndcg_at_k, recall_at_k
from src.models.content_based import ATRIBUTOS_LIBRO
from src.models.regla_atributos import ReglaAtributosRecommender
from src.models.router import RouterRecommender

SEEDS_VAL = [42, 1, 2]
SEEDS_TEST = [42, 1, 2, 3, 4]
K = 10
# Hasta 10.000: en la primera corrida (grilla hasta 100) el peso del autor quedo
# en el borde. Con pesos tan altos el autor domina al resto de los bloques en
# todos los lectores y el ranking deja de cambiar (se verifica abajo).
GRILLA = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]
# umbrales del hibrido conmutado ALS + content-based con atributos: los mismos
# que se probaron para el hibrido con el Two-Tower (Tabla 3.5)
UMBRALES = [0, 5, 10, 20, 30, 50, 100]
HIBRIDO_CBA = "Híbrido ALS + CB con atributos"
VARIANTES_REGLA = {
    "autor": ("autor",),
    "autor+editorial": ("autor", "editorial"),
    "autor+editorial+genero": ("autor", "editorial", "genero"),
}
M_POP = CONFIG_FINAL["popularity"]["m"]
SALIDA = dir_resultados()
UNIVERSO = Path(__file__).resolve().parents[1] / "data" / "processed" / "universo.parquet"
PARES = [
    ("Regla", "Two-Tower"), ("Regla", "ALS"), ("Regla", "Popularidad"),
    ("Content-based con atributos", "Content-based"),
    ("Content-based con atributos", "Two-Tower"),
    ("Híbrido conmutado", "Regla"),
    (HIBRIDO_CBA, "Híbrido conmutado"), (HIBRIDO_CBA, "Two-Tower"),
    # contra ALS: la tesis afirma que el hibrido conmutado es el unico de los
    # 17 modelos que supera a ALS en ambos protocolos (el par del hibrido es el
    # control: tiene que reproducir los p-valores de los experimentos 10 y 31)
    (HIBRIDO_CBA, "ALS"), ("Content-based con atributos", "ALS"), ("Híbrido conmutado", "ALS"),
]


class Multi:
    """Evalua varios modelos sobre exactamente los mismos candidatos: evaluate()
    arma la lista de cada lector una sola vez y este envoltorio se la pasa a
    todos. Al evaluador le devuelve el ranking del primero, cuyas metricas
    sirven de control del recalculo (tienen que coincidir exactas)."""

    def __init__(self, modelos: dict):
        self.modelos = modelos
        self.primero = next(iter(modelos))
        self.rankings = {n: {} for n in modelos}

    def predict_rating(self, *args):
        return 0.0

    def rank_topk(self, id_lector, candidatos, k):
        for n, m in self.modelos.items():
            self.rankings[n][id_lector] = m.rank_topk(id_lector, candidatos, k)
        return self.rankings[self.primero][id_lector]


class RegistroBloques:
    """Guarda, por lector, los candidatos y los bloques del puntaje del
    content-based con atributos, para barrer los pesos sin rearmar nada."""

    def __init__(self, cb):
        self.cb = cb
        self.datos = {}

    def rank_topk(self, id_lector, candidatos, k):
        self.datos[id_lector] = (list(candidatos), self.cb._bloques(id_lector, candidatos))
        return list(candidatos)


def ranking_cb(candidatos, bloques, pesos, media_global):
    """Mismas operaciones, en el mismo orden, que ContentBasedRecommender._scores
    con ranking="perfil" y `pesos_atributos=pesos`."""
    if bloques is None:
        s = np.full(len(candidatos), media_global, dtype=np.float32)
    else:
        resumen, validos, sumas = bloques
        s = resumen.copy()
        for a in ATRIBUTOS_LIBRO:
            p = float(pesos.get(a, 0.0))
            if p:
                s[validos] += (p * sumas[a]).astype(np.float32)
    orden = np.argsort(s)[::-1]
    return [candidatos[i] for i in orden]


def metricas(rankings, evaluacion, train_libros):
    """NDCG@10 y Recall@10 por lector (en el orden del groupby, como evaluate)
    y acierto por interaccion."""
    nd, rc, items = [], [], []
    for lector, g in evaluacion.groupby("id_lector"):
        pos = dict(zip(g["id_libro"], g["rating"]))
        rk = rankings[lector]
        nd.append(ndcg_at_k(pos, rk, K))
        rc.append(recall_at_k(set(pos), rk, K))
        top = set(rk[:K])
        for b in pos:
            items.append((lector, b, b in top, b not in train_libros))
    items = pd.DataFrame(items, columns=["id_lector", "id_libro", "hit", "sin_historial"])
    return np.array(nd), np.array(rc), items


def resumen_metricas(nd, rc, items):
    return {
        "ndcg@10": nd.mean(), "recall@10": rc.mean(),
        "hit@10_frio": items.loc[items["sin_historial"], "hit"].mean(),
        "hit@10_calido": items.loc[~items["sin_historial"], "hit"].mean(),
    }


def etiquetador(train):
    meta = pd.read_parquet(UNIVERSO).set_index("id_libro")
    autor = meta["autor"].dropna().to_dict()
    libros_train = set(train["id_libro"])
    autores_train = {autor[b] for b in libros_train if b in autor}
    autores_lector = (train.assign(a=train["id_libro"].map(autor)).dropna(subset=["a"])
                      .groupby("id_lector")["a"].apply(set).to_dict())

    def grupo(lector, libro):
        a = autor.get(libro)
        if a is not None and a in autores_lector.get(lector, ()):
            g = "autor leído"
        elif a is not None and a in autores_train:
            g = "autor conocido, no leído"
        else:
            g = "autor desconocido"
        return ("con historial" if libro in libros_train else "sin historial") + ", " + g

    return grupo


def _p(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float("nan") if np.allclose(a, b) else float(wilcoxon(a, b).pvalue)


# --------------------------------------------------------------------------- A
def parte_validacion():
    print("=" * 78 + "\nA) VALIDACION\n", flush=True)
    train, val, universo = cargar_datos(split="validation", comun=True)
    train_libros = set(train["id_libro"])
    # pesos_atributos=None: el content-based de solo resumen (la config final
    # incorpora los atributos desde el 2026-11-06, despues de este experimento)
    cb = crear_modelo("content_based", criticas_variant="tune", pesos_atributos=None)
    cb.fit(train)
    cb_bloques = crear_modelo("content_based", criticas_variant="tune",
                              pesos_atributos={a: 1.0 for a in ATRIBUTOS_LIBRO})
    cb_bloques.fit(train)
    pop = crear_modelo("popularity")
    pop.fit(train)

    filas, registros, nd_base = [], {}, {}
    for seed in SEEDS_VAL:
        t0 = time.time()
        reglas = {}
        for v, niveles in VARIANTES_REGLA.items():
            reglas[f"Regla ({v})"] = ReglaAtributosRecommender(niveles=niveles, m=M_POP, seed=seed)
            reglas[f"Regla ({v})"].fit(train)
        reg = RegistroBloques(cb_bloques)
        multi = Multi({"Content-based": cb, **reglas, "Popularidad": pop, "_bloques": reg})
        r = evaluate(multi, val, universo, train=train, seed=seed)
        for nombre in multi.modelos:
            if nombre == "_bloques":
                continue
            nd, rc, items = metricas(multi.rankings[nombre], val, train_libros)
            if nombre == multi.primero:
                assert np.isclose(nd.mean(), r["ndcg@10"], rtol=0, atol=1e-12), (nd.mean(), r["ndcg@10"])
                assert np.isclose(items.loc[items.sin_historial, "hit"].mean(), r["hitrate@10_cold"], atol=1e-12)
                nd_base[seed] = nd
            filas.append({"parte": "variantes", "modelo": nombre, "seed": seed,
                          **resumen_metricas(nd, rc, items)})
        registros[seed] = reg.datos
        print(f"  seed {seed}: evaluacion lista ({time.time() - t0:.0f}s)", flush=True)

    def evaluar_pesos(pesos):
        por_seed = {}
        for seed in SEEDS_VAL:
            rk = {l: ranking_cb(c, b, pesos, cb_bloques.media_global) for l, (c, b) in registros[seed].items()}
            por_seed[seed] = metricas(rk, val, train_libros)
        return por_seed

    # barrido por coordenadas: autor, editorial, genero; se repite hasta que
    # una pasada completa no cambie nada
    pesos = {a: 0.0 for a in ATRIBUTOS_LIBRO}
    cache = {}

    def objetivo(p):
        clave = tuple(p[a] for a in ATRIBUTOS_LIBRO)
        if clave not in cache:
            cache[clave] = evaluar_pesos(p)
            ndm = np.mean([cache[clave][s][0].mean() for s in SEEDS_VAL])
            filas.append({"parte": "barrido", "modelo": "Content-based con atributos",
                          "seed": "media", "peso_autor": clave[0], "peso_editorial": clave[1],
                          "peso_genero": clave[2], "ndcg@10": ndm})
        return np.mean([cache[clave][s][0].mean() for s in SEEDS_VAL])

    mejor = objetivo(pesos)
    for pasada in range(4):
        cambio = False
        for a in ATRIBUTOS_LIBRO:
            for valor in GRILLA:
                cand = {**pesos, a: valor}
                val_ndcg = objetivo(cand)
                if val_ndcg > mejor + 1e-12:
                    mejor, pesos, cambio = val_ndcg, cand, True
            print(f"  pasada {pasada + 1}, {a:9s}: pesos={pesos} ndcg={mejor:.4f}", flush=True)
        if not cambio:
            break
    for a in ATRIBUTOS_LIBRO:
        if pesos[a] == GRILLA[-1]:
            anterior = objetivo({**pesos, a: GRILLA[-2]})
            print(f"  AVISO: el peso de {a} quedo en el borde de la grilla ({GRILLA[-1]}); con "
                  f"{GRILLA[-2]} el NDCG@10 es {anterior:.6f} contra {mejor:.6f}"
                  + (" (meseta: el ranking ya no cambia)" if abs(anterior - mejor) < 1e-9 else ""), flush=True)

    # control: la clase real con los pesos elegidos da exactamente lo mismo. En
    # la misma evaluacion, el hibrido conmutado ALS + content-based con
    # atributos con cada umbral (ALS entrenado por semilla, como en la 3.7)
    elegido = {a: p for a, p in pesos.items() if p}
    cba = crear_modelo("content_based", criticas_variant="tune", pesos_atributos=elegido)
    cba.fit(train)
    for seed in SEEDS_VAL:
        cf = crear_modelo("cf_classic", seed=seed)
        cf.fit(train)
        hibridos = {}
        for u in UMBRALES:
            hibridos[f"{HIBRIDO_CBA} (umbral {u})"] = RouterRecommender(umbral=u, seed=seed, cf=cf, tt=cba)
            hibridos[f"{HIBRIDO_CBA} (umbral {u})"].fit(train)
        multi = Multi({"Content-based con atributos": cba, **hibridos})
        r = evaluate(multi, val, universo, train=train, seed=seed)
        for nombre in hibridos:
            nd, rc, items = metricas(multi.rankings[nombre], val, train_libros)
            filas.append({"parte": "hibrido", "modelo": nombre, "seed": seed, **resumen_metricas(nd, rc, items)})
        nd_barrido = cache[tuple(pesos[a] for a in ATRIBUTOS_LIBRO)][seed][0]
        assert np.isclose(r["ndcg@10"], nd_barrido.mean(), rtol=0, atol=1e-9), (r["ndcg@10"], nd_barrido.mean())
        nd, rc, items = metricas(multi.rankings["Content-based con atributos"], val, train_libros)
        filas.append({"parte": "variantes", "modelo": "Content-based con atributos", "seed": seed,
                      "peso_autor": pesos["autor"], "peso_editorial": pesos["editorial"],
                      "peso_genero": pesos["genero"], **resumen_metricas(nd, rc, items),
                      "dif_vs_cb": nd.mean() - nd_base[seed].mean(), "p_vs_cb": _p(nd, nd_base[seed])})

    d = pd.DataFrame(filas)
    d.to_csv(SALIDA / "autor_contenido_validacion.csv", index=False)
    v = d[d["parte"] == "variantes"].groupby("modelo")[["ndcg@10", "recall@10", "hit@10_frio", "hit@10_calido"]].mean()
    print("\n  Validacion, media de 3 semillas:\n" + v.round(4).to_string(), flush=True)
    cba_filas = d[(d["parte"] == "variantes") & (d["modelo"] == "Content-based con atributos")]
    print(f"\n  Content-based con atributos, pesos {elegido}: dif vs content-based por semilla "
          f"{cba_filas['dif_vs_cb'].round(4).tolist()}, p {cba_filas['p_vs_cb'].map('{:.2g}'.format).tolist()}",
          flush=True)
    reglas_val = v.loc[[f"Regla ({x})" for x in VARIANTES_REGLA], "ndcg@10"]
    variante = reglas_val.idxmax()[len("Regla ("):-1]
    print(f"  Regla elegida en validacion: {variante}", flush=True)
    h = d[d["parte"] == "hibrido"].groupby("modelo")[["ndcg@10", "hit@10_frio", "hit@10_calido"]].mean()
    print("\n  Hibrido ALS + content-based con atributos (validacion):\n" + h.round(4).to_string(), flush=True)
    umbral = int(h["ndcg@10"].idxmax().split("umbral ")[1].rstrip(")"))
    print(f"  Umbral elegido en validacion: {umbral}", flush=True)
    return elegido, variante, umbral


# ------------------------------------------------------------------------ B y C
def top_k_full(modelo, usuarios, catalogo, historial, k):
    salida = {}
    for lector in usuarios:
        ya = historial.get(lector, set())
        cand = [b for b in catalogo if b not in ya] if ya else list(catalogo)
        salida[lector] = modelo.rank_topk(lector, cand, k)
    return salida


def registrar(modelos_rk, evaluacion, train_libros, grupo, protocolo, seed, filas_m, filas_g, items_todos,
              nd_por_modelo, filas_l):
    lectores = list(evaluacion.groupby("id_lector").groups.keys())  # mismo orden que metricas()
    for nombre, rk in modelos_rk.items():
        nd, rc, items = metricas(rk, evaluacion, train_libros)
        nd_por_modelo[nombre] = nd
        filas_l.append(pd.DataFrame({"protocolo": protocolo, "seed": seed, "modelo": nombre,
                                     "id_lector": lectores, "ndcg@10": nd, "recall@10": rc}))
        items["grupo"] = [grupo(l, b) for l, b in zip(items["id_lector"], items["id_libro"])]
        items["modelo"], items["protocolo"], items["seed"] = nombre, protocolo, seed
        items_todos.append(items)
        filas_m.append({"protocolo": protocolo, "seed": seed, "modelo": nombre,
                        **resumen_metricas(nd, rc, items),
                        "sin_historial_en_listas": np.mean([np.mean([b not in train_libros for b in rk[l][:K]])
                                                            for l in rk])})
        for g, gi in items.groupby("grupo"):
            filas_g.append({"protocolo": protocolo, "seed": seed, "modelo": nombre, "grupo": g,
                            "interacciones": len(gi), "hit@10": gi["hit"].mean()})


def parte_test(pesos, variante, umbral_cba):
    print("\n" + "=" * 78 + f"\nB) TEST, negativos muestreados (regla: {variante}; content-based con "
          f"atributos: {pesos}; umbral del hibrido con el content-based: {umbral_cba})\n", flush=True)
    train, test, universo = cargar_datos(split="test", comun=True)
    train_libros = set(train["id_libro"])
    grupo = etiquetador(train)
    frio = test[~test["id_libro"].isin(train_libros)]
    g = pd.Series([grupo(l, b) for l, b in zip(frio["id_lector"], frio["id_libro"])]).value_counts(normalize=True)
    print("  Control de grupos (libros sin historial):\n" + g.round(4).to_string(), flush=True)

    cb = crear_modelo("content_based", pesos_atributos=None)
    cb.fit(train)
    cba = crear_modelo("content_based", pesos_atributos=pesos)
    cba.fit(train)
    pop = crear_modelo("popularity")
    pop.fit(train)
    publicados = pd.read_csv(SALIDA / "router_pareado_sampleado.csv").set_index("seed")
    full_publicado = pd.read_csv(SALIDA / "catalogo_completo_por_modelo.csv").set_index("modelo")

    filas_m, filas_g, filas_p, items_todos, filas_l = [], [], [], [], []
    for seed in SEEDS_TEST:
        t0 = time.time()
        cf = crear_modelo("cf_classic", seed=seed)
        cf.fit(train)
        tt = crear_modelo("two_tower", seed=seed)
        tt.fit(train)
        ro = crear_hibrido(cf, tt, seed=seed)
        ro.fit(train)
        regla = ReglaAtributosRecommender(niveles=VARIANTES_REGLA[variante], m=M_POP, seed=seed)
        regla.fit(train)
        ro_cba = RouterRecommender(umbral=umbral_cba, seed=seed, cf=cf, tt=cba)
        ro_cba.fit(train)
        modelos = {"ALS": cf, "Two-Tower": tt, "Híbrido conmutado": ro, "Content-based": cb,
                   "Content-based con atributos": cba, HIBRIDO_CBA: ro_cba, "Regla": regla,
                   "Popularidad": pop}
        t_fit = time.time() - t0

        multi = Multi(modelos)
        r = evaluate(multi, test, universo, train=train, seed=seed)
        nd_m = {}
        registrar(multi.rankings, test, train_libros, grupo, "muestreado", seed, filas_m, filas_g, items_todos, nd_m,
                  filas_l)
        assert np.isclose(nd_m["ALS"].mean(), r["ndcg@10"], rtol=0, atol=1e-12)
        for a, b in PARES:
            filas_p.append({"protocolo": "muestreado", "seed": seed, "a": a, "b": b,
                            "dif_ndcg": nd_m[a].mean() - nd_m[b].mean(), "p_ndcg": _p(nd_m[a], nd_m[b])})
        ctrl = {n: nd_m[n].mean() - publicados.loc[seed, c]
                for n, c in [("ALS", "ndcg_cf"), ("Two-Tower", "ndcg_tt"), ("Híbrido conmutado", "ndcg_ro")]}
        fm = pd.DataFrame([f for f in filas_m if f["seed"] == seed and f["protocolo"] == "muestreado"])
        print(f"  seed {seed} (fit {t_fit:.0f}s, total {time.time() - t0:.0f}s) | control vs exp. 10: "
              + ", ".join(f"{n} {d:+.1e}" for n, d in ctrl.items()), flush=True)
        print(fm.set_index("modelo")[["ndcg@10", "hit@10_frio", "hit@10_calido"]].round(4).to_string(), flush=True)

        if seed == 42:
            print("\n  C) catalogo completo, semilla 42", flush=True)
            usuarios = sorted(test["id_lector"].unique())
            historial = train.groupby("id_lector")["id_libro"].apply(set).to_dict()
            rk_full, nd_f = {}, {}
            for nombre, modelo in modelos.items():
                t1 = time.time()
                rk_full[nombre] = top_k_full(modelo, usuarios, list(universo), historial, K)
                print(f"    {nombre:28s} {time.time() - t1:.0f}s", flush=True)
            registrar(rk_full, test, train_libros, grupo, "catalogo completo", seed, filas_m, filas_g,
                      items_todos, nd_f, filas_l)
            for a, b in PARES:
                filas_p.append({"protocolo": "catalogo completo", "seed": seed, "a": a, "b": b,
                                "dif_ndcg": nd_f[a].mean() - nd_f[b].mean(), "p_ndcg": _p(nd_f[a], nd_f[b])})
            for n in ("ALS", "Two-Tower", "Híbrido conmutado"):
                print(f"    control vs exp. 31, {n}: {nd_f[n].mean() - full_publicado.loc[n, 'ndcg@10_full']:+.1e}",
                      flush=True)
            ff = pd.DataFrame([f for f in filas_m if f["protocolo"] == "catalogo completo"])
            print(ff.set_index("modelo")[["ndcg@10", "hit@10_frio", "hit@10_calido",
                                          "sin_historial_en_listas"]].round(4).to_string() + "\n", flush=True)

        pd.DataFrame(filas_m).to_csv(SALIDA / "autor_contenido_test.csv", index=False)
        pd.DataFrame(filas_g).to_csv(SALIDA / "autor_contenido_grupos.csv", index=False)
        pd.DataFrame(filas_p).to_csv(SALIDA / "autor_contenido_pareado.csv", index=False)
        pd.concat(items_todos, ignore_index=True).to_parquet(SALIDA / "autor_contenido_por_item.parquet", index=False)
        # NDCG@10 y Recall@10 por lector: cualquier par se puede testear despues
        # sin volver a correr
        pd.concat(filas_l, ignore_index=True).to_parquet(SALIDA / "autor_contenido_por_lector.parquet", index=False)

    return pd.concat(items_todos, ignore_index=True)


def bootstrap(items, n=2000, semilla=0):
    """IC 95% de la diferencia de acierto entre modelos, por grupo, remuestreando
    lectores. En el protocolo muestreado, el acierto de cada interaccion es la
    media de las cinco semillas."""
    rng = np.random.default_rng(semilla)
    filas = []
    for protocolo, ip in items.groupby("protocolo"):
        media = ip.groupby(["modelo", "grupo", "id_lector", "id_libro"])["hit"].mean().unstack("modelo")
        for a, b in [("Two-Tower", "Regla"), ("Two-Tower", "Content-based con atributos"),
                     ("Regla", "Content-based con atributos"), ("Híbrido conmutado", HIBRIDO_CBA)]:
            grupos_ = list(media.groupby(level="grupo"))
            # ademas de cada grupo, el total de cada segmento de libros
            for seg in ("sin historial", "con historial"):
                grupos_.append((f"{seg}, total", media[media.index.get_level_values("grupo").str.startswith(seg)]))
            for grupo_, gm in grupos_:
                dif = (gm[a] - gm[b]).groupby(level="id_lector").agg(["sum", "count"])
                idx = rng.integers(0, len(dif), size=(n, len(dif)))
                s, c = dif["sum"].to_numpy(), dif["count"].to_numpy()
                boot = s[idx].sum(1) / c[idx].sum(1)
                filas.append({"protocolo": protocolo, "grupo": grupo_, "a": a, "b": b,
                              "interacciones": int(c.sum()), "dif_hit": s.sum() / c.sum(),
                              "ic_inf": np.quantile(boot, 0.025), "ic_sup": np.quantile(boot, 0.975)})
    d = pd.DataFrame(filas)
    d.to_csv(SALIDA / "autor_contenido_bootstrap.csv", index=False)
    return d


def main():
    t0 = time.time()
    pesos, variante, umbral_cba = parte_validacion()
    items = parte_test(pesos, variante, umbral_cba)
    d = bootstrap(items)
    g = pd.read_csv(SALIDA / "autor_contenido_grupos.csv")
    tabla = g.groupby(["protocolo", "grupo", "modelo"])["hit@10"].mean().unstack("modelo")
    print("\n" + "=" * 78 + "\nAcierto por grupo (muestreado: media de 5 semillas)\n" + tabla.round(3).to_string())
    print("\nDiferencias con IC 95% (bootstrap por lector)\n" + d.round(4).to_string(index=False))
    print(f"\nTiempo total: {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
