"""Tablas de los Anexos A y B de la tesis (2026-10-29).

Anexo A: configuracion final de los diecisiete modelos (desde src/config_final.py
y los valores por defecto de cada clase) y el detalle del ajuste de los modelos
de referencia que resume la Tabla 3.7. Anexo B: el detalle de las pruebas del
Two-Tower que resume la Tabla 3.8 y la calibracion de la salida de los modelos
de ranking.

Mismo formato que experimentos/32_tablas_capitulo_4.py: una linea "::tabla" con
el epigrafe y la tabla en markdown, con la primera celda vacia en las filas
siguientes de cada grupo. Reemplaza a los informes de los experimentos 23 y
24 (retirados el 2026-11-09) y lee los mismos CSV, con los nombres y el
formato de la tesis. Como en ellos, quedan fuera las corridas
invalidas: los ejes l2 y learning_rate del experimento 06 y el l2 del tuning de
regresion del experimento 03, que no tenian efecto; sus mediciones validas son
las del experimento 20.

Ademas de las tablas, imprime los valores que cita el texto de los anexos.

Uso:  python experimentos/34_tablas_anexos.py
Salida: informes/tablas_anexos.md
"""

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.config_final import CONFIG_FINAL  # noqa: E402

RES = RAIZ / "resultados"
SALIDA = RAIZ / "informes" / "tablas_anexos.md"
MENOS = "−"
POT = {1e-5: "10⁻⁵", 1e-4: "10⁻⁴", 1e-3: "10⁻³", 1e-2: "10⁻²"}


def f4(v):
    return "—" if v is None or pd.isna(v) else f"{v:.4f}"


def d4(v):
    """Diferencia con signo y menos tipografico, como en la Tabla 3.8 (sin signo si redondea a cero)."""
    return "0.0000" if round(v, 4) == 0 else f"{v:+.4f}".replace("-", MENOS)


def coma(v, n=1):
    s = f"{v:,.{n}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def entero(v):
    return coma(v, 0)


def num(v):
    """Valor de un hiperparametro como en la Tabla 3.7: punto de miles y coma decimal."""
    if isinstance(v, str):
        if v in ("True", "False"):
            return {"True": "Sí", "False": "No"}[v]
        try:
            v = float(v)
        except ValueError:
            return v
    if float(v).is_integer():
        return entero(v)
    return f"{v:.10f}".rstrip("0").replace(".", ",")


def md(epigrafe, encabezado, filas):
    out = [f"::tabla {epigrafe}", "| " + " | ".join(encabezado) + " |", "|" + "---|" * len(encabezado)]
    out += ["| " + " | ".join(str(c) for c in f) + " |" for f in filas]
    return "\n".join(out)


def agrupar(filas_por_grupo):
    """[(grupo, [fila sin la celda de grupo, ...]), ...] -> filas con la primera celda solo al inicio."""
    out = []
    for grupo, filas in filas_por_grupo:
        for i, f in enumerate(filas):
            out.append([grupo if i == 0 else ""] + list(f))
    return out


def defaults(fn):
    return {k: p.default for k, p in inspect.signature(fn).parameters.items() if p.default is not inspect.Parameter.empty}


def medias(csv, clave, cols=("ndcg@10", "hit_cold", "hit_warm")):
    d = pd.read_csv(RES / csv)
    m = d.groupby(clave, sort=False)[[c for c in cols if c in d.columns]].mean()
    n = d.groupby(clave, sort=False).size() if "seed" in d.columns else None
    return m, n


# ================================================================ Anexo A
def tabla_a1(textos):
    from src.models.cf_classic import CFClassicRecommender
    from src.models.neural_cf import NeuralCFRecommender, _build_ncf
    from src.models.router import RouterRecommender
    from src.models.two_tower import ContentItemTower, TwoTowerRecommender

    c = CONFIG_FINAL
    cf = {**defaults(CFClassicRecommender.__init__), **c["cf_classic"]}
    arq = defaults(_build_ncf)
    ncf_g = {**defaults(NeuralCFRecommender.__init__), **c["neural_cf_regression"]}
    ncf_r = {**defaults(NeuralCFRecommender.__init__), **c["neural_cf_ranking"]}
    tt = {**defaults(TwoTowerRecommender.__init__), **c["two_tower"]}
    ttr = {**defaults(TwoTowerRecommender.__init__), **c["two_tower_regression"]}
    hib = {**defaults(RouterRecommender.__init__), **c["router"]}
    cb = c["content_based"]["pesos_atributos"]
    # 2026-11-08: ponderacion de cada lectura por la nota (peso_nota) y
    # hibrido que promedia ALS y el Two-Tower en los libros con historial
    pondera = {None: "", "lineal": ", con cada lectura ponderada por su puntuación",
               2.0: ", con cada lectura ponderada por el cuadrado de su puntuación"}[tt["peso_nota"]]
    libros_tt = ("sin interacciones" if hib["umbral"] == 0 else f"con hasta {hib['umbral']} interacciones")
    if hib["modo"] == "mixto":
        pesos = ("con igual peso" if hib["peso_cf"] == 0.5 else
                 f"con peso {num(hib['peso_cf'])} para ALS y {num(1 - hib['peso_cf'])} para el Two-Tower")
        desc_hib = (f"Two-Tower en los libros {libros_tt} y, en el resto, promedio de los percentiles de ALS y del "
                    f"Two-Tower {pesos}, ambos con sus configuraciones finales")
    else:
        desc_hib = (f"Two-Tower en los libros {libros_tt} y ALS en el resto, con sus configuraciones finales; "
                    f"combinación por percentiles")
    pmf, nmf, svd = c["pmf"], c["nmf"], c["svd"]
    assert not nmf["biased"] and tt["content_source"] == ttr["content_source"] == "resumen"
    assert (tt["emb_dim"], tt["batch_size"], tt["learning_rate"]) == (ttr["emb_dim"], ttr["batch_size"], ttr["learning_rate"])
    assert tt["l2"] in POT and ttr["l2"] == 0 and ncf_r["l2"] == 0
    capas_ncf = ", ".join(str(u) for u in arq["mlp_layers"][:-1]) + f" y {arq['mlp_layers'][-1]}"
    mitad = tt["emb_dim"] // 2  # identificador y salida de la red de contenido (ContentItemTower)
    # activaciones y dropout de las capas ocultas, que la tabla da por escrito: se verifican contra los modelos
    ncf_ocultas = [(c.units, c.activation.__name__) for c in _build_ncf(2, 2).layers
                   if type(c).__name__ == "Dense" and c.name != "salida"]
    assert ncf_ocultas == [(u, "relu") for u in arq["mlp_layers"]], ncf_ocultas
    red_tt = [(type(c).__name__, getattr(c, "units", getattr(c, "rate", None)),
               getattr(getattr(c, "activation", None), "__name__", None))
              for c in ContentItemTower(2, 8, emb_dim=tt["emb_dim"]).content_net.layers]
    assert red_tt == [("Dense", 128, "gelu"), ("Dropout", 0.1, None), ("Dense", 64, "gelu"),
                      ("Dense", mitad, "linear")], red_tt
    filas = [
        ["Aleatorio", "Sin hiperparámetros"],
        ["Popularidad", f"Peso del prior m = {entero(c['popularity']['m'])}"],
        ["Item-kNN", f"Similitud coseno con contracción (*shrink*) de {entero(c['item_knn']['shrink'])}; "
                     f"{entero(c['item_knn']['k'])} vecinos"],
        ["User-kNN", f"Similitud coseno con contracción (*shrink*) de {entero(c['user_knn']['shrink'])}; "
                     f"{entero(c['user_knn']['k'])} vecinos"],
        # surprise, valores por defecto de bsl_options: ALS, 10 iteraciones, reg_u=15, reg_i=10
        ["BaselineOnly", "Sesgos estimados por mínimos cuadrados alternados, con los valores por defecto de "
                         "surprise: diez iteraciones y regularización de 15 para el lector y de 10 para el libro"],
        # surprise SVD(biased=False); la tasa es la de surprise por defecto (lr_all=0.005)
        ["PMF", f"{pmf['n_factors']} factores; regularización {num(pmf['reg_all'])}; {pmf['n_epochs']} épocas; "
                f"tasa de aprendizaje 0,005; sin sesgos"],
        ["NMF", f"{nmf['n_factors']} factores; regularización de "
                + (f"{num(nmf['reg_pu'])} para el lector y para el libro" if nmf["reg_pu"] == nmf["reg_qi"] else
                   f"{num(nmf['reg_pu'])} para el lector y de {num(nmf['reg_qi'])} para el libro")
                + f"; {nmf['n_epochs']} épocas; sin sesgos"],
        ["SVD", f"{svd['n_factors']} factores; regularización {num(svd['reg_all'])}; {svd['n_epochs']} épocas; "
                f"tasa de aprendizaje {num(svd['lr_all'])}"],
        ["ALS", f"{cf['als_factors']} factores; regularización {num(cf['als_regularization'])}; "
                f"{cf['als_iterations']} iteraciones; peso de la confianza α = {num(cf['als_alpha'])}"],
        ["BPR-MF", f"{c['bpr_mf']['factors']} factores; tasa de aprendizaje {num(c['bpr_mf']['learning_rate'])}; "
                   f"regularización {num(c['bpr_mf']['regularization'])}; {c['bpr_mf']['iterations']} iteraciones"],
        ["EASE", f"λ = {entero(c['ease']['lambda_'])}; matriz binaria de interacciones"],
        ["Neural CF (regresión)", f"*Embeddings* de {arq['emb_dim_mf']} dimensiones para la factorización y de "
                                  f"{arq['emb_dim_mlp']} para la red, con capas ocultas de {capas_ncf} unidades con "
                                  f"activación ReLU; error cuadrático medio; Adam con tasa de aprendizaje 0,001; "
                                  f"lotes de {entero(ncf_g['batch_size'])}; {ncf_g['epochs']} épocas; "
                                  f"regularización L2 {num(ncf_g['l2'])}"],
        ["Neural CF (*ranking*)", f"Misma arquitectura; entropía cruzada binaria con {ncf_r['n_negativos']} negativos "
                                  f"por positivo; {ncf_r['epochs']} épocas; sin regularización"],
        ["*Content-based*", f"Resumen codificado con paraphrase-multilingual-mpnet-base-v2, junto con la codificación "
                            f"*one-hot* del autor, la editorial y el género, con pesos de {entero(cb['autor'])}, "
                            f"{entero(cb['editorial'])} y {entero(cb['genero'])} respecto del resumen; perfil del lector "
                            f"como suma de los vectores de sus libros, ponderados por la puntuación; orden por "
                            f"similitud con el perfil"],
        ["Two-Tower (regresión)", f"Misma arquitectura que el Two-Tower (*ranking*); error cuadrático medio, sin "
                                  f"negativos; {ttr['epochs']} épocas; sin regularización"],
        ["Two-Tower (*ranking*)", f"Espacio común de {tt['emb_dim']} dimensiones; resumen y género procesados por una "
                                  f"red densa de 128, 64 y {mitad} unidades, con activación GELU en las dos primeras "
                                  f"y un *dropout* de 0,1 después de la primera; autor y editorial de "
                                  f"{tt['emb_dim'] // 4} "
                                  f"dimensiones; identificador de {mitad} dimensiones; *dropout* de *cold-start* "
                                  f"{num(tt['cs_drop'])}; pérdida BPR con {tt['n_negativos']} negativos por positivo{pondera}; "
                                  f"Adam con tasa de aprendizaje {num(tt['learning_rate'])}; lotes de "
                                  f"{entero(tt['batch_size'])}; {tt['epochs']} épocas; regularización L2 {POT[tt['l2']]}"],
        ["Híbrido conmutado", desc_hib],
    ]
    return md("Tabla A.1. Configuración final de cada modelo. Elaboración propia.", ["Modelo", "Configuración final"],
              filas)


PARAM = {
    "m": "Peso del prior m", "k": "Vecinos k", "shrink": "Contracción (*shrink*)",
    "als_factors": "Factores", "svd_factors": "Factores", "n_factors": "Factores", "factors": "Factores",
    "als_regularization": "Regularización", "svd_reg_all": "Regularización", "reg_all": "Regularización",
    "regularization": "Regularización", "reg_pu": "Regularización del lector", "reg_qi": "Regularización del libro",
    "n_epochs": "Épocas", "svd_epochs": "Épocas", "epochs": "Épocas",
    "lr_all": "Tasa de aprendizaje", "svd_lr": "Tasa de aprendizaje", "learning_rate": "Tasa de aprendizaje",
    "iterations": "Iteraciones", "biased": "Sesgos", "lambda_": "λ", "valores": "Valores de la matriz",
    "l2": "Regularización L2", "content_source": "Fuente de contenido", "ranking": "Criterio de orden",
    "peso_autor": "Peso del autor", "peso_editorial": "Peso de la editorial", "peso_genero": "Peso del género",
}
VALOR = {("content_source", "ambos"): "Resumen y críticas",
         ("content_source", "criticas_con_fallback"): "Críticas con respaldo en el resumen",
         ("valores", "rating"): "Puntuaciones", ("ranking", "perfil"): "Similitud al perfil"}


def igual(a, b):
    if isinstance(b, bool) or str(a) in ("True", "False"):
        return str(a) == str(b)
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def ronda_03(archivo, metrica, solo=None, excluir=()):
    """Barrido de 03_tuning: (config actual) y un parametro por fila -> (base, [(param, valor, metrica)])."""
    d = pd.read_csv(RES / archivo, dtype={"valor": str})
    if solo:
        d = d[(d.parametro == "(config actual)") | d.parametro.str.startswith(solo)]
    base = d.loc[d.parametro == "(config actual)", metrica].iloc[0]
    filas = [(r.parametro, r.valor, r[metrica]) for _, r in d.iterrows()
             if r.parametro != "(config actual)" and (r.parametro, r.valor) not in excluir]
    return base, filas


def ronda_revision(archivo, metrica):
    """Barrido de 20_revision_de_modelos, con la config en una sola columna ('als_alpha=3.0 als_factors=20')."""
    d = pd.read_csv(RES / archivo)
    d = d[(d.fase == "barrido") & (d.split == "validation")]
    base = d.loc[d.config == "(config final)", metrica].iloc[0]
    filas = []
    for _, r in d[d.config != "(config final)"].iterrows():
        pares = dict(p.split("=") for p in r.config.split(" "))
        if set(pares) == {"als_alpha", "als_factors"}:
            filas.append(("als_alpha+als_factors", f"α = {num(pares['als_alpha'])}; "
                                                   f"{num(pares['als_factors'])} factores", r[metrica]))
        else:
            (p, v), = pares.items()
            filas.append((p, v, r[metrica]))
    return base, filas


def rondas_atributos(textos):
    """Pesos del autor, la editorial y el genero del content-based (experimento 38, 2026-12-09): barrido por
    coordenadas con la semilla 42, una ronda por pasada con los pesos que cambian en ella. Como los pesos se
    agregan de a uno, cada fila incluye los cambios de las anteriores. La ultima pasada no cambia ningun peso y
    queda fuera."""
    d = pd.read_csv(RES / "tuning_content_based_atributos.csv")
    pesos = ["peso_autor", "peso_editorial", "peso_genero"]
    s42 = d[d.barrido == "semilla 42"].reset_index(drop=True)
    tres = d[d.barrido == "media de tres semillas"].reset_index(drop=True)
    # la configuracion final se eligio con la media de tres semillas (experimento 36): la semilla 42 sola
    # elige los mismos pesos en cada paso
    assert s42[["pasada", "atributo"] + pesos].equals(tres[["pasada", "atributo"] + pesos])
    previa = inicio = s42.iloc[0]
    assert previa.atributo == "punto de partida" and (previa[pesos] == 0).all()
    rondas = []
    for _, g in s42[s42.pasada > 0].groupby("pasada"):
        partida, filas = previa, []
        for _, r in g.iterrows():
            cambia = [p for p in pesos if r[p] != previa[p]]
            assert cambia in ([], [f"peso_{r.atributo}"]), (r.pasada, r.atributo, cambia)
            if cambia:
                filas.append((cambia[0], r[cambia[0]], r["ndcg@10_seed42"]))
            previa = r
        if filas:
            txt = ("Resumen; similitud al perfil" if (partida[pesos] == 0).all() else
                   f"Autor {num(partida.peso_autor)}; editorial {num(partida.peso_editorial)}; "
                   f"género {num(partida.peso_genero)}")
            rondas.append((txt, (partida["ndcg@10_seed42"], filas)))
    assert {p: previa[f"peso_{p}"] for p in ("autor", "editorial", "genero")} == \
        CONFIG_FINAL["content_based"]["pesos_atributos"]
    textos["A.2 content-based sin y con los atributos, por semilla"] = "; ".join(
        f"{s}: {inicio[f'ndcg@10_seed{s}']:.4f} -> {previa[f'ndcg@10_seed{s}']:.4f} "
        f"(x{previa[f'ndcg@10_seed{s}'] / inicio[f'ndcg@10_seed{s}']:.2f})" for s in (42, 1, 2))
    return rondas


def filas_modelo(rondas, final, rmse=False):
    """rondas: [(partida, (base, filas))]. En negrita, los cambios que se incorporan a la config final."""
    out = []
    for i, (partida, (base, filas)) in enumerate(rondas):
        etq = "Punto de partida" + (f" (ronda {i + 1})" if len(rondas) > 1 else "")
        out.append([etq, partida, f4(base), "—"])
        for p, v, x in filas:
            txt = VALOR.get((p, v), num(v) if p != "als_alpha+als_factors" else v)
            if p in final and igual(v, final[p]):
                txt = f"**{txt}**"
            out.append([PARAM.get(p, "Peso de la confianza α y factores"), txt, f4(x), d4(x - base)])
    return out


def tabla_a2(textos):
    c = CONFIG_FINAL
    from src.models.cf_classic import CFClassicRecommender
    cf = {**defaults(CFClassicRecommender.__init__), **c["cf_classic"]}
    als_ini = "10 factores; regularización 0,05; α = 1"
    cb_ini = "Resumen; orden por puntuación predicha"
    cb_final = {**c["content_based"], **{f"peso_{k}": v for k, v in c["content_based"]["pesos_atributos"].items()}}
    cb_rondas = [(cb_ini, ronda_03("tuning_content_based.csv", "ndcg@10")),
                 (cb_ini, ronda_revision("revision_modelos_cb.csv", "ndcg@10")), *rondas_atributos(textos)]
    # la ronda 3 parte del ranking por similitud al perfil que elige la ronda 2
    assert f4(cb_rondas[2][1][0]) == f4(dict(((p, v), x) for p, v, x in cb_rondas[1][1][1])[("ranking", "perfil")])
    modelos = [
        ("Popularidad", c["popularity"], [("m = 20", ronda_03("tuning_popularity.csv", "ndcg@10"))]),
        ("Item-kNN", c["item_knn"], [("k = 2.000; *shrink* = 1.000", ronda_03("tuning_item_knn.csv", "ndcg@10"))]),
        ("User-kNN", c["user_knn"], [("k = 300; *shrink* = 100", ronda_03("tuning_user_knn_ronda1.csv", "ndcg@10")),
                                     ("k = 300; *shrink* = 1.000", ronda_03("tuning_user_knn.csv", "ndcg@10"))]),
        # tuning_cf_classic.csv repite los valores de partida (10 factores, regularizacion 0,05) y barre
        # tambien los del SVD, que no mueven el ranking de ALS: quedan fuera
        ("ALS", cf, [(als_ini, ronda_03("tuning_cf_classic.csv", "ndcg@10", solo="als_",
                                        excluir={("als_factors", "10"), ("als_regularization", "0.05")})),
                     (als_ini, ronda_revision("revision_modelos_als.csv", "ndcg@10"))]),
        ("BPR-MF", c["bpr_mf"], [("64 factores; tasa 0,01; regularización 0,01; 100 iteraciones",
                                  ronda_03("tuning_bpr_mf_ronda1.csv", "ndcg@10")),
                                 ("64 factores; tasa 0,005; regularización 0,01; 100 iteraciones",
                                  ronda_03("tuning_bpr_mf.csv", "ndcg@10"))]),
        ("EASE", c["ease"], [("λ = 500; matriz binaria", ronda_03("tuning_ease.csv", "ndcg@10"))]),
        ("Neural CF (*ranking*)", c["neural_cf_ranking"],
         [("5 épocas; sin regularización", ronda_03("tuning_neural_cf_ranking.csv", "ndcg@10"))]),
        ("*Content-based*", cb_final, cb_rondas),
    ]
    filas = agrupar([(n, filas_modelo(r, final)) for n, final, r in modelos])
    # confirmacion del content-based con tres semillas (la base de la semilla 42 es la del barrido)
    cb = pd.read_csv(RES / "revision_modelos_cb.csv")
    cb = cb[cb.split == "validation"]
    base = cb[cb.config == "(config final)"].drop_duplicates("seed").set_index("seed")["ndcg@10"]
    var = cb[(cb.fase == "confirmacion") & (cb.config == "ranking=perfil")].set_index("seed")["ndcg@10"]
    textos["A.2 content-based perfil menos base, por semilla"] = (var - base).round(4).to_string()
    return md("Tabla A.2. Ajuste de los modelos de referencia que se seleccionan por NDCG@10 (validación, semilla 42). "
              "Δ: variación de NDCG@10 respecto del punto de partida de la ronda. En negrita, los cambios que se "
              "incorporan a la configuración final. Elaboración propia.",
              ["Modelo", "Hiperparámetro", "Valor", "NDCG@10", "Δ NDCG@10"], filas)


def tabla_a3(textos):
    c = CONFIG_FINAL
    from src.models.cf_classic import CFClassicRecommender
    cf = {**defaults(CFClassicRecommender.__init__), **c["cf_classic"]}
    modelos = [
        ("PMF", c["pmf"], [("20 factores; regularización 0,1; 20 épocas", ronda_03("tuning_pmf_ronda1.csv", "rmse")),
                           ("20 factores; regularización 0,2; 40 épocas", ronda_03("tuning_pmf_ronda2.csv", "rmse")),
                           ("20 factores; regularización 0,3; 100 épocas", ronda_03("tuning_pmf.csv", "rmse"))]),
        ("NMF", c["nmf"], [("15 factores; 50 épocas; regularización 0,06; sin sesgos",
                            ronda_03("tuning_nmf_ronda1.csv", "rmse")),
                           ("30 factores; 100 épocas; regularización 0,2; con sesgos",
                            ronda_03("tuning_nmf_ronda2.csv", "rmse")),
                           ("30 factores; 100 épocas; regularización 0,4; con sesgos",
                            ronda_03("tuning_nmf.csv", "rmse"))]),
        # la ronda 1 del SVD repite los valores de partida (50 factores, regularizacion 0,1)
        ("SVD", cf, [("50 factores; regularización 0,1; 20 épocas; tasa 0,005",
                      ronda_03("tuning_cf_classic_rmse_ronda1.csv", "rmse",
                               excluir={("svd_factors", "50"), ("svd_reg_all", "0.1")})),
                     ("20 factores; regularización 0,1; 20 épocas; tasa 0,005",
                      ronda_03("tuning_cf_classic_rmse.csv", "rmse"))]),
        ("Neural CF (regresión)", c["neural_cf_regression"],
         [("20 épocas; regularización 0,01", ronda_03("tuning_neural_cf_regression.csv", "rmse"))]),
    ]
    filas = agrupar([(n, filas_modelo(r, final, rmse=True)) for n, final, r in modelos])
    v = pd.read_csv(RES / "tabla_maestra_validation.csv").set_index("modelo")
    textos["A.3 RMSE en validacion (tres semillas)"] = v[["rmse", "rmse_sd"]].round(4).to_string()
    return md("Tabla A.3. Ajuste de los modelos de referencia que se seleccionan por RMSE (validación, semilla 42). "
              "Δ: variación del RMSE respecto del punto de partida de la ronda, en la que un valor negativo indica "
              "una mejora. En negrita, los cambios que se incorporan a la configuración final. Elaboración propia.",
              ["Modelo", "Hiperparámetro", "Valor", "RMSE", "Δ RMSE"], filas)


# ================================================================ Anexo B
def fila(et, sem, r, cols=("ndcg@10", "hit_cold", "hit_warm")):
    return [et] + ([str(sem)] if sem is not None else []) + [f4(r.get(c)) if r is not None else "—" for c in cols]


def tabla_b1(textos):
    m, n = medias("revalidacion_negativos.csv", "config")
    usadas = ["hibrida (config final)", "solo-ID (sin contenido)", "solo-contenido (sin ID)", "torre usuario = items",
              "torre usuario = texto propio"]
    # el CSV trae tambien la mezcla lineal con el content-based anterior (una semilla), que no se reporta:
    # la vigente es la del experimento 26 (Tabla 3.6)
    assert set(n[usadas]) == {3}
    m = m.loc[usadas]
    grupos = [
        ("Referencia", [("Configuración vigente", m.loc["hibrida (config final)"])]),
        ("Torre del libro", [("Solo identificador (sin contenido ni atributos)", m.loc["solo-ID (sin contenido)"]),
                             ("Solo resumen y género (sin identificador, autor ni editorial)",
                              m.loc["solo-contenido (sin ID)"])]),
        ("Torre del lector", [("Identificador + perfil de contenido de los libros leídos", m.loc["torre usuario = items"]),
                              ("Identificador + perfil de las críticas escritas",
                               m.loc["torre usuario = texto propio"])]),
    ]
    # perfil de autores (y editoriales) en la torre del lector, contra la
    # configuracion vigente de ese momento (experimento 40, 2026-11-08)
    f40 = RES / "mejoras_two_tower.csv"
    if f40.exists():
        e = pd.read_csv(f40).query("modelo == 'Two-Tower'").rename(
            columns={"hit@10_frio": "hit_cold", "hit@10_calido": "hit_warm"})
        assert (e.groupby("variante").seed.nunique() == 3).all()
        e = e.groupby("variante")[["ndcg@10", "hit_cold", "hit_warm"]].mean()
        grupos.append(("Perfil de autores", [
            ("Configuración vigente", e.loc["vigente"]),
            ("Identificador + perfil de autores de los libros leídos", e.loc["perfil autor"]),
            ("Identificador + perfil de autores y editoriales de los libros leídos",
             e.loc["perfil autor y editorial"])]))
    filas = agrupar([(g, [fila(et, None, r) for et, r in v]) for g, v in grupos])
    textos["B.1 diferencias contra la configuracion vigente"] = m.sub(m.loc["hibrida (config final)"]).round(4).to_string()
    return md("Tabla B.1. Variantes de la composición de las torres del Two-Tower (validación, promedio de tres "
              "semillas). Cada grupo se compara con la configuración vigente al momento de la prueba. Elaboración "
              "propia.",
              ["Prueba", "Variante", "NDCG@10", "*Hit*@10 frío", "*Hit*@10 cálido"], filas)


def tabla_b2(textos):
    t3 = pd.read_csv(RES / "tuning_two_tower.csv").set_index(["parametro", "valor"])["ndcg@10"]
    m5, n5 = medias("features_nuevas.csv", "config")
    m18, n18 = medias("ventana_de_contexto.csv", "ventana")
    m19, n19 = medias("sentimiento_escalar.csv", "config")
    grupos = [
        ("Promedio de las críticas", [fila("Resumen (configuración vigente)", 1, {"ndcg@10": t3[("(config actual)", "-")]}),
                                      fila("Resumen + promedio de las críticas", 1,
                                           {"ndcg@10": t3[("content_source", "ambos")]})]),
        ("Críticas por polaridad", [fila("Resumen (configuración vigente)", n5["base (autor, resumen)"],
                                         m5.loc["base (autor, resumen)"]),
                                    fila("Críticas separadas por polaridad, en lugar del resumen",
                                         n5["criticas polaridad"], m5.loc["criticas polaridad"]),
                                    fila("Resumen + críticas separadas por polaridad", n5["resumen + crit. polaridad"],
                                         m5.loc["resumen + crit. polaridad"])]),
        ("Sentimiento de las críticas", [fila("Resumen (configuración vigente)", n19["base (config final)"],
                                              m19.loc["base (config final)"]),
                                         fila("Resumen + sentimiento de las críticas", n19["+ sentimiento escalar"],
                                              m19.loc["+ sentimiento escalar"])]),
        ("Longitud del resumen", [fila("Primeros 128 *tokens* (configuración vigente)", n18["128 (actual)"],
                                       m18.loc["128 (actual)"]),
                                  fila("Resumen completo, hasta 512 *tokens*", n18["512"], m18.loc["512"])]),
    ]
    filas = agrupar(grupos)
    textos["B.2 longitud del resumen"] = (m18.loc["512"] - m18.loc["128 (actual)"]).round(4).to_string()
    return md("Tabla B.2. Variantes del contenido textual del libro en el Two-Tower (validación). Cada grupo se compara "
              "con la configuración vigente al momento de la prueba. Elaboración propia.",
              ["Prueba", "Variante", "Semillas", "NDCG@10", "*Hit*@10 frío", "*Hit*@10 cálido"], filas)


def base_exp06():
    """Base del experimento 06: es la misma corrida que la base del barrido del 20 (semilla 42, misma
    configuracion efectiva), que si guarda los aciertos por segmento."""
    t6 = pd.read_csv(RES / "tuning_tt_nunca_tuneados.csv", dtype={"valor": str})
    d20 = pd.read_csv(RES / "revision_modelos_tt.csv")
    b20 = d20[(d20.fase == "barrido") & (d20.split == "validation") & (d20.config == "(config final)")].iloc[0]
    b6 = t6.loc[t6.parametro == "(config actual)", "ndcg@10"].iloc[0]
    assert b6 == b20["ndcg@10"], (b6, b20["ndcg@10"])
    return t6.set_index(["parametro", "valor"]), b20


def tabla_b3(textos):
    t3 = pd.read_csv(RES / "tuning_two_tower.csv").set_index(["parametro", "valor"])["ndcg@10"]
    m5, n5 = medias("features_nuevas.csv", "config")
    t6, b20 = base_exp06()
    conf = pd.read_csv(RES / "tuning_tt_confirmacion.csv")
    conf = conf[conf.parametro == "cat_dim"]
    base6 = {"ndcg@10": b20["ndcg@10"], "hit_cold": b20["hitrate@10_cold"]}

    def r6(p, v):
        r = t6.loc[(p, v)]
        return {"ndcg@10": r["ndcg@10"], "hit_cold": r["hit_cold"]}

    grupos = [
        ("Género y autor", [fila("Resumen, género y autor (configuración vigente)", 1,
                                 {"ndcg@10": t3[("(config actual)", "-")]}),
                            fila("Sin género", 1, {"ndcg@10": t3[("use_genero", "False")]}),
                            fila("Sin autor", 1, {"ndcg@10": t3[("use_autor", "False")]})]),
        ("Autor y editorial", [fila("Autor (configuración vigente)", n5["base (autor, resumen)"],
                                    m5.loc["base (autor, resumen)"]),
                               fila("Sin atributos categóricos", n5["sin categoricos"], m5.loc["sin categoricos"]),
                               fila("Editorial en lugar de autor", n5["solo editorial"], m5.loc["solo editorial"]),
                               fila("Autor + editorial", n5["autor + editorial"], m5.loc["autor + editorial"])]),
        ("*Dropout* y dimensión de los atributos", [
            fila("Configuración vigente", 1, base6),
            fila("*Dropout* de los atributos: 0,1", 1, r6("cat_drop", "0.1")),
            fila("*Dropout* de los atributos: 0,3", 1, r6("cat_drop", "0.3")),
            fila("*Dropout* de los atributos: 0,5", 1, r6("cat_drop", "0.5")),
            fila("Autor y editorial de 16 dimensiones (en lugar de 32)", 1, r6("cat_dim", "16")),
            fila("Autor y editorial de 64 dimensiones (en lugar de 32)", 1, r6("cat_dim", "64"))]),
        ("Confirmación de las 64 dimensiones", [
            fila("Autor y editorial de 32 dimensiones (configuración vigente)", len(conf), {"ndcg@10": conf.base.mean()}),
            fila("Autor y editorial de 64 dimensiones", len(conf), {"ndcg@10": conf.variante.mean()})]),
    ]
    filas = agrupar(grupos)
    d5 = pd.read_csv(RES / "features_nuevas.csv").pivot_table(index="seed", columns="config", values="ndcg@10")
    textos["B.3 autor + editorial menos base, por semilla"] = (d5["autor + editorial"]
                                                              - d5["base (autor, resumen)"]).round(4).to_string()
    textos["B.3 confirmacion 64 dimensiones, por semilla"] = conf.set_index("seed").delta.round(4).to_string()
    return md("Tabla B.3. Variantes de los atributos categóricos del libro en el Two-Tower (validación). Cada grupo se "
              "compara con la configuración vigente al momento de la prueba. Elaboración propia.",
              ["Prueba", "Variante", "Semillas", "NDCG@10", "*Hit*@10 frío", "*Hit*@10 cálido"], filas)


def tabla_b4(textos):
    t3 = pd.read_csv(RES / "tuning_two_tower.csv").set_index(["parametro", "valor"])["ndcg@10"]
    t6, b20 = base_exp06()
    d20 = pd.read_csv(RES / "revision_modelos_tt.csv")
    v = d20[d20.split == "validation"].rename(columns={"hitrate@10_cold": "hit_cold", "hitrate@10_warm": "hit_warm"})
    barr = v[v.fase == "barrido"].set_index("config")

    def r6(p, val):
        r = t6.loc[(p, val)]
        return {"ndcg@10": r["ndcg@10"], "hit_cold": r["hit_cold"]}

    # confirmacion de l2=1e-5: la base de la semilla 42 es la del barrido
    conf = v[v.fase == "confirmacion"]
    base_c = pd.concat([barr.loc[["(config final)"]].assign(seed=42), conf[conf.config == "(config final)"]])
    var_c = conf[conf.config == "l2=1e-05"]
    assert sorted(base_c.seed) == sorted(var_c.seed) == [1, 2, 42]
    cols = ["ndcg@10", "hit_cold", "hit_warm"]
    grupos = [
        ("Negativos, dimensión, *dropout* y épocas", [
            fila("Configuración vigente", 1, {"ndcg@10": t3[("(config actual)", "-")]}),
            fila("4 negativos por positivo (en lugar de 8)", 1, {"ndcg@10": t3[("n_negativos", "4")]}),
            fila("16 negativos por positivo", 1, {"ndcg@10": t3[("n_negativos", "16")]}),
            fila("*Embeddings* de 64 dimensiones (en lugar de 128)", 1, {"ndcg@10": t3[("emb_dim", "64")]}),
            fila("*Dropout* de *cold-start* 0 (en lugar de 0,3)", 1, {"ndcg@10": t3[("cs_drop", "0.0")]}),
            fila("*Dropout* de *cold-start* 0,5", 1, {"ndcg@10": t3[("cs_drop", "0.5")]}),
            fila("10 épocas (en lugar de 5)", 1, {"ndcg@10": t3[("epochs", "10")]})]),
        ("Lote, tasa de aprendizaje y regularización", [
            fila("Configuración vigente", 1, barr.loc["(config final)"]),
            fila("Lotes de 2.048 (en lugar de 8.192)", 1, r6("batch_size", "2048")),
            fila("Lotes de 4.096", 1, r6("batch_size", "4096")),
            fila("Lotes de 16.384", 1, r6("batch_size", "16384")),
            fila("Tasa con calentamiento y decaimiento", 1, r6("lr_schedule", "True")),
            fila("Minería de cuatro negativos difíciles", 1, r6("num_hard_negatives", "4")),
            fila("Regularización L2 10⁻⁵ (en lugar de 0)", 1, barr.loc["l2=1e-05"]),
            fila("Regularización L2 10⁻⁴", 1, barr.loc["l2=0.0001"]),
            fila("Regularización L2 10⁻³", 1, barr.loc["l2=0.001"]),
            fila("Tasa de aprendizaje 0,0003 (en lugar de 0,001)", 1, barr.loc["learning_rate=0.0003"]),
            fila("Tasa de aprendizaje 0,003", 1, barr.loc["learning_rate=0.003"]),
            fila("Tasa de aprendizaje 0,01", 1, barr.loc["learning_rate=0.01"])]),
        ("Confirmación de la regularización", [
            fila("Configuración vigente", 3, base_c[cols].mean()),
            fila("Regularización L2 10⁻⁵", 3, var_c[cols].mean())]),
    ]
    # ponderacion de cada interaccion por su nota (experimentos 40 y 42,
    # 2026-11-08): se adopta la cuadratica
    f40, f42 = RES / "mejoras_two_tower.csv", RES / "ajuste_peso_nota_y_mixto.csv"
    if f40.exists() and f42.exists():
        ren = {"hit@10_frio": "hit_cold", "hit@10_calido": "hit_warm"}
        e40 = pd.read_csv(f40).query("modelo == 'Two-Tower'").rename(columns=ren).groupby("variante")[cols].mean()
        e42 = pd.read_csv(f42).rename(columns=ren).groupby("modelo")[cols].mean()
        assert np.allclose(e40.loc["vigente"], e42.loc["TT vigente"])
        grupos.append(("Ponderación de cada interacción por su puntuación", [
            fila("Configuración vigente (sin ponderar)", 3, e42.loc["TT vigente"]),
            fila("Peso proporcional a la puntuación", 3, e40.loc["peso por nota (lineal)"]),
            fila("Peso 1 con puntuación de 7 o más y 0,5 en el resto", 3, e40.loc["peso por nota (umbral 7)"]),
            fila("Peso proporcional al cuadrado de la puntuación", 3, e42.loc["TT nota^2"]),
            fila("Peso proporcional al cubo de la puntuación", 3, e42.loc["TT nota^3"]),
            fila("Peso proporcional a la cuarta potencia de la puntuación", 3, e42.loc["TT nota^4"])]))
    filas = agrupar(grupos)
    d = var_c.set_index("seed")["ndcg@10"] - base_c.set_index("seed")["ndcg@10"]
    textos["B.4 l2=1e-5 menos base, por semilla"] = d.round(4).to_string()
    textos["B.4 confirmacion, medias"] = pd.DataFrame({"base": base_c[cols].mean(), "l2": var_c[cols].mean()}).round(4).to_string()
    return md("Tabla B.4. Variantes de los hiperparámetros de entrenamiento del Two-Tower (validación). Cada grupo se "
              "compara con la configuración vigente al momento de la prueba. Elaboración propia.",
              ["Prueba", "Variante", "Semillas", "NDCG@10", "*Hit*@10 frío", "*Hit*@10 cálido"], filas)


def tabla_b5(textos):
    d = pd.read_csv(RES / "objetivo_controlado.csv")
    # las dos corridas de "regresion + categoricos" son la misma configuracion: el l2 de 0,001 no tenia
    # efecto cuando se midio (ver docstring); se promedian
    d["config"] = d["config"].replace({"reg + cats (l2=0.001)": "reg + cats", "reg + cats (l2=0.0, CONTROL)": "reg + cats"})
    m = d.groupby("config", sort=False)[["ndcg@10", "hit_cold", "rmse"]].mean()
    sem = d.groupby("config", sort=False).seed.nunique()
    e3 = pd.read_csv(RES / "tuning_two_tower_regression.csv", dtype={"valor": str})
    e3 = e3[e3.parametro.isin(["(config actual)", "epochs"])].set_index(["parametro", "valor"])["rmse"]
    r20 = pd.read_csv(RES / "revision_modelos_ttr.csv").rename(columns={"hitrate@10_cold": "hit_cold"})
    r20 = r20[(r20.fase == "barrido") & (r20.split == "validation")].set_index("config")
    cols = ("ndcg@10", "hit_cold", "rmse")
    sin_rmse = dict(m.loc["rank + cats (l2=0.0) = final"])
    sin_rmse["rmse"] = None  # la salida de la variante de ranking no esta en la escala de las puntuaciones
    grupos = [
        ("Objetivo y atributos", [
            fila("Regresión sin atributos categóricos (configuración vigente)", sem["reg (config actual, sin cats)"],
                 m.loc["reg (config actual, sin cats)"], cols),
            fila("Regresión con atributos categóricos", sem["reg + cats"], m.loc["reg + cats"], cols),
            fila("*Ranking* con atributos categóricos", sem["rank + cats (l2=0.0) = final"], sin_rmse, cols)]),
        ("Épocas", [fila("10 épocas (configuración vigente)", 1, {"rmse": e3[("(config actual)", "-")]}, cols),
                    fila("5 épocas", 1, {"rmse": e3[("epochs", "5")]}, cols),
                    fila("20 épocas", 1, {"rmse": e3[("epochs", "20")]}, cols)]),
        ("Regularización", [fila("Sin regularización (configuración vigente)", 1, r20.loc["(config final)"], cols),
                            fila("Regularización L2 10⁻⁴", 1, r20.loc["l2=0.0001"], cols),
                            fila("Regularización L2 10⁻³", 1, r20.loc["l2=0.001"], cols),
                            fila("Regularización L2 10⁻²", 1, r20.loc["l2=0.01"], cols)]),
    ]
    filas = agrupar(grupos)
    textos["B.5 objetivo y atributos"] = m.round(4).to_string()
    return md("Tabla B.5. Variantes del Two-Tower de regresión, que se selecciona por RMSE (validación). Cada grupo se "
              "compara con la configuración vigente al momento de la prueba. El RMSE de la variante de *ranking* no "
              "se incluye, ya que su salida no se encuentra en la escala de las puntuaciones. Elaboración propia.",
              ["Prueba", "Variante", "Semillas", "NDCG@10", "*Hit*@10 frío", "RMSE"], filas)


def tabla_b6(textos):
    d = pd.read_csv(RES / "calibracion_ranking.csv")
    assert d.ranking_identico.all()
    modelos = {"two_tower": "Two-Tower (*ranking*)", "neural_cf_ranking": "Neural CF (*ranking*)"}
    nombres = {"ninguna": "Sin calibrar", "afin": "Afín", "isotonica": "Isotónica"}
    grupos = [(et, [[nombres[r.calibracion], f4(r.rmse), f4(r.mae), f4(r["ndcg@10"])]
                    for _, r in d[d.modelo == k].iterrows()]) for k, et in modelos.items()]
    filas = agrupar(grupos)
    textos["B.6 calibracion"] = d.round(4).to_string()
    return md("Tabla B.6. Error de predicción de las variantes de *ranking* del Two-Tower y de Neural CF, sin calibrar "
              "y con su salida calibrada sobre el conjunto de entrenamiento (test, semilla 42). Elaboración propia.",
              ["Modelo", "Calibración", "RMSE", "MAE", "NDCG@10"], filas)


def main():
    textos = {}
    tablas = [t(textos) for t in (tabla_a1, tabla_a2, tabla_a3, tabla_b1, tabla_b2, tabla_b3, tabla_b4, tabla_b5,
                                  tabla_b6)]
    SALIDA.parent.mkdir(parents=True, exist_ok=True)  # informes/ no se versiona
    SALIDA.write_text("# Tablas de los Anexos A y B\n\nGenerado por experimentos/34_tablas_anexos.py. No editar a "
                      "mano.\n\n" + "\n\n".join(tablas) + "\n", encoding="utf-8")
    for k, v in textos.items():
        print(f"\n== {k}\n{v}")
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    sys.exit(main())
