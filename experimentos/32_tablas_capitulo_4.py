"""Tablas de las secciones 4.4 a 4.11 de la tesis (2026-10-13).

Cada tabla se arma a partir de los CSV de resultados/, sin valores tipeados a
mano, en el formato del borrador de la tesis: una linea "::tabla" con
el epigrafe y la tabla en markdown. En las filas agrupadas, la primera celda
queda vacia en las filas siguientes del grupo.

Ademas de las tablas, imprime los valores derivados que cita el texto
(diferencias, semillas significativas, proporciones), para verificarlos.

Uso:  python experimentos/32_tablas_capitulo_4.py
Salida: informes/tablas_capitulo_4.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "resultados"
SALIDA = RAIZ / "informes" / "tablas_capitulo_4.md"
MENOS = "−"

FAMILIAS = [
    ("Sin personalización", ["Aleatorio", "Popularidad"]),
    ("Vecindad", ["Item-kNN", "User-kNN"]),
    ("Factorización", ["BaselineOnly", "PMF", "NMF", "SVD"]),
    ("*Ranking* implícito", ["ALS", "BPR-MF", "EASE"]),
    ("Neuronales con identificadores", ["Neural CF (regresión)", "Neural CF (*ranking*)"]),
    ("Contenido", ["*Content-based*"]),
    ("Modelo propuesto", ["Two-Tower (regresión)", "Two-Tower (*ranking*)", "Híbrido conmutado"]),
]
# nombres de los CSV -> nombres de la tesis
NOMBRES = {
    "CF clasico": "ALS", "Neural CF (reg)": "Neural CF (regresión)", "Neural CF (rank)": "Neural CF (*ranking*)",
    "Neural CF (regresion)": "Neural CF (regresión)", "Neural CF (ranking)": "Neural CF (*ranking*)",
    "Content-based": "*Content-based*", "Content-based (resumen)": "*Content-based*",
    "Two-Tower (reg)": "Two-Tower (regresión)", "Two-Tower (rank)": "Two-Tower (*ranking*)",
    "Two-Tower (regresion)": "Two-Tower (regresión)", "Two-Tower (ranking)": "Two-Tower (*ranking*)",
    "ROUTER": "Híbrido conmutado",
}
SEG_LIBRO = {"0": "0", "1": "1", "2": "2", "3-5": "3 a 5", "6-20": "6 a 20", "21-100": "21 a 100", "101+": "Más de 100"}
SEG_LECTOR = {"0": "0", "1-5": "1 a 5", "6-20": "6 a 20", "21-100": "21 a 100", "101+": "Más de 100"}


def f4(v):
    return f"{v:.4f}"


def d4(v):
    """Diferencia con signo y menos tipografico, como en la Tabla 3.8."""
    return f"{v:+.4f}".replace("-", MENOS)


def coma(v, n=1):
    """Decimal con coma y punto de miles (prosa y magnitudes que no son metricas)."""
    s = f"{v:,.{n}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def entero(v):
    return coma(v, 0)


def pct(v, n=1):
    return coma(100 * v, n) + "%"


def negrita(celdas, idx):
    return [f"**{c}**" if i in idx else c for i, c in enumerate(celdas)]


def mejor(valores, mayor=True):
    v = np.asarray(valores, dtype=float)
    obj = np.nanmax(v) if mayor else np.nanmin(v)
    return {i for i, x in enumerate(v) if np.isclose(x, obj, rtol=0, atol=5e-5)}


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


def semillas_sig(ps):
    return f"{int(sum(p < 0.05 for p in ps))} de {len(ps)}"


# ---------------------------------------------------------------- 4.4
def tabla_4_5(textos):
    c = pd.read_csv(RES / "curva_de_cruce.csv", dtype={"segmento": str})
    perfil = pd.read_csv(RES / "perfil_segmentos.csv", dtype={"segmento": str}).set_index("segmento")
    m = c.groupby(["segmento", "modelo"], sort=False)["hit@10"].mean().unstack()
    n = c[c.seed == c.seed.iloc[0]].groupby("segmento", sort=False)["n"].first()
    filas = []
    for seg, etq in SEG_LIBRO.items():
        vals = [m.loc[seg, "CF"], m.loc[seg, "Two-Tower"], m.loc[seg, "ROUTER"]]
        celdas = negrita([f4(v) for v in vals], mejor(vals))
        filas.append([etq, pct(n[seg] / n.sum()), f"{perfil.loc[seg, 'anio_edicion_mediana']:.0f}"] + celdas)
    textos["4.4 libros"] = m.round(4).loc[list(SEG_LIBRO)].to_string()
    textos["4.4 perfil"] = perfil.round(3).to_string()
    return md("Tabla 4.5. Acierto (*hit*@10) de ALS, el Two-Tower y el híbrido conmutado según la cantidad de "
              "interacciones del libro en el entrenamiento, en test (negativos muestreados, promedio de tres semillas), "
              "junto con la proporción de las interacciones de test y la mediana del año de edición en las "
              "interacciones de cada segmento. "
              "En negrita, el mejor valor de cada fila. Elaboración propia.",
              ["Interacciones del libro en entrenamiento", "Proporción de las interacciones de test",
               "Año de edición (mediana)", "ALS", "Two-Tower", "Híbrido conmutado"], filas)


def tabla_4_6(textos):
    c = pd.read_csv(RES / "cold_start_lector.csv", dtype={"segmento": str}).set_index("segmento")
    filas = []
    for seg, etq in SEG_LECTOR.items():
        vals = [c.loc[seg, k] for k in ("Popularidad", "CF clasico", "Two-Tower", "ROUTER")]
        filas.append([etq, entero(c.loc[seg, "n_usuarios"])] + negrita([f4(v) for v in vals], mejor(vals)))
    c["tt_menos_als"] = c["Two-Tower"] - c["CF clasico"]
    c["hib_menos_tt"] = c["ROUTER"] - c["Two-Tower"]
    textos["4.4 lectores"] = c.round(4).to_string()
    return md("Tabla 4.6. NDCG@10 según la cantidad de interacciones del lector en el entrenamiento, en test "
              "(negativos muestreados, semilla 42). En negrita, el mejor valor de cada fila. Elaboración propia.",
              ["Interacciones del lector en entrenamiento", "Lectores", "Popularidad", "ALS", "Two-Tower",
               "Híbrido conmutado"], filas)


# ---------------------------------------------------------------- 4.5
def tabla_4_7(textos):
    cols = ["ndcg@10", "hit_cold", "hit_warm"]
    f5 = pd.read_csv(RES / "features_nuevas.csv").groupby("config", sort=False)[cols].mean()
    f19 = pd.read_csv(RES / "sentimiento_escalar.csv").groupby("config", sort=False)[cols].mean()
    grupos = [
        ("Fuente de contenido", [("Resumen (configuración vigente)", f5.loc["base (autor, resumen)"]),
                                 ("Críticas separadas por polaridad, en lugar del resumen", f5.loc["criticas polaridad"]),
                                 ("Resumen + críticas separadas por polaridad", f5.loc["resumen + crit. polaridad"])]),
        ("Sentimiento de las críticas", [("Resumen (configuración vigente)", f19.loc["base (config final)"]),
                                         ("Resumen + sentimiento de las críticas", f19.loc["+ sentimiento escalar"])]),
    ]
    filas = agrupar([(g, [[et] + [f4(r[c]) for c in cols] for et, r in v]) for g, v in grupos])
    d = pd.concat({"exp05": f5.sub(f5.loc["base (autor, resumen)"]), "exp19": f19.sub(f19.loc["base (config final)"])})
    textos["4.5 diferencias contra su base"] = d.round(4).to_string()
    return md("Tabla 4.7. Variantes del Two-Tower que incorporan las críticas como contenido del libro (validación, "
              "promedio de tres semillas). Cada grupo se compara con la configuración vigente al momento de la "
              "prueba. Elaboración propia.",
              ["Prueba", "Variante", "NDCG@10", "*Hit*@10 frío", "*Hit*@10 cálido"], filas)


def tabla_4_8(textos):
    p = pd.read_csv(RES / "perfil_segmentos.csv", dtype={"segmento": str}).set_index("segmento")
    g = pd.read_csv(RES / "cobertura_criticas.csv").set_index("estadistica")["valor"]
    filas = []
    for seg, etq in SEG_LIBRO.items():
        med = p.loc[seg, "mediana_criticas_si_tiene"]
        filas.append([etq, pct(p.loc[seg, "interacciones_con_criticas"]), "—" if pd.isna(med) else entero(med)])
    textos["4.5 cobertura"] = g.to_string()
    return md("Tabla 4.8. Disponibilidad de críticas utilizables según la cantidad de interacciones del libro en el "
              "entrenamiento: proporción de las interacciones de test sobre libros con al menos una crítica y "
              "mediana de críticas de esos libros. Elaboración propia.",
              ["Interacciones del libro en entrenamiento", "Interacciones de test sobre libros con críticas",
               "Críticas por libro (mediana)"], filas)


# ---------------------------------------------------------------- 4.6
def tabla_4_9(textos):
    a = pd.read_csv(RES / "ablacion_two_tower_resumen.csv").set_index("variante")
    def fila(v, et):
        r = a.loc[v]
        if v == "final":
            return [et, f4(r["ndcg@10"]), "—", "—", f4(r["hitrate@10_cold"]), f4(r["hitrate@10_warm"])]
        return [et, f4(r["ndcg@10"]), d4(r["dif_ndcg"]), f"{int(r['semillas_p<0.05'])} de 3",
                f4(r["hitrate@10_cold"]), f4(r["hitrate@10_warm"])]
    grupos = [
        ("Referencia", [fila("final", "Configuración final")]),
        ("Composición de la torre", [fila("sin_contenido", "Solo identificador (sin contenido ni atributos)"),
                                     fila("sin_identificador", "Solo resumen y género (sin identificador, autor ni editorial)")]),
        ("Contenido y atributos", [fila("sin_resumen", "Sin resumen"), fila("sin_genero", "Sin género"),
                                   fila("sin_autor", "Sin autor"), fila("sin_editorial", "Sin editorial"),
                                   fila("sin_autor_ni_editorial", "Sin autor ni editorial")]),
        ("Entrenamiento", [fila("sin_dropout_cold_start", "Sin *dropout* de *cold-start*")]),
    ]
    textos["4.6 ablacion"] = a.round(4).to_string()
    return md("Tabla 4.9. Ablación del Two-Tower sobre su configuración final (validación, promedio de tres semillas). "
              "Δ: variación de NDCG@10 respecto de la configuración final. La penúltima columna indica en cuántas "
              "semillas el test de Wilcoxon por lector arroja un p-valor menor a 0,05. Elaboración propia.",
              ["Grupo", "Variante", "NDCG@10", "Δ NDCG@10", "Semillas con p < 0,05", "*Hit*@10 frío",
               "*Hit*@10 cálido"], agrupar(grupos))


def tabla_4_10(textos):
    f = RES / "autor_por_segmento.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    m = d.groupby(["segmento", "variante"])["hit@10"].mean().unstack()
    n = d[d.seed == d.seed.iloc[0]].groupby("segmento")["interacciones"].first()
    total = n.sum()
    filas = []
    for seg, et in [("sin historial, autor conocido", "Sin historial, autor conocido"),
                    ("sin historial, autor desconocido", "Sin historial, autor desconocido"),
                    ("con historial", "Con historial")]:
        filas.append([et, pct(n[seg] / total), f4(m.loc[seg, "final"]), f4(m.loc[seg, "sin_autor"]),
                      d4(m.loc[seg, "sin_autor"] - m.loc[seg, "final"])])
    textos["4.6 autor"] = m.assign(dif=m["sin_autor"] - m["final"], n=n).round(4).to_string()
    return md("Tabla 4.10. Acierto (*hit*@10) del Two-Tower con y sin el atributo de autor, según el historial del "
              "libro y el autor aparezca o no en el entrenamiento (validación, promedio de tres semillas). "
              "Elaboración propia.",
              ["Libros", "Proporción de las interacciones de validación", "Configuración final", "Sin autor",
               "Diferencia"], filas)


# ---------------------------------------------------------------- 4.7
def tabla_4_11(textos):
    r = pd.read_csv(RES / "router_pareado_sampleado.csv")
    modelos = [("ALS", "cf"), ("Two-Tower", "tt"), ("Fusión de percentiles", "fu"), ("Híbrido conmutado", "ro")]
    # 2026-11-08: con el hibrido que promedia en los libros con historial, el
    # experimento 10 suma el control de conmutacion pura ("sw"); va antes del
    # hibrido para que este quede ultimo, como en la tabla anterior
    if "ndcg_sw" in r.columns:
        modelos.insert(3, ("Conmutación pura", "sw"))
    metricas = ["ndcg", "recall", "hit_cold", "hit_warm"]
    vals = {m: [r[f"{m}_{k}"].mean() for _, k in modelos] for m in metricas}
    best = {m: mejor(vals[m]) for m in metricas}
    filas = []
    for i, (et, _) in enumerate(modelos):
        filas.append([et] + [f"**{f4(vals[m][i])}**" if i in best[m] else f4(vals[m][i]) for m in metricas])
    ic = pd.read_csv(RES / "intervalos_confianza.csv")
    textos["4.7 medias"] = pd.DataFrame(vals, index=[e for e, _ in modelos]).round(4).to_string()
    i = {k: j for j, (_, k) in enumerate(modelos)}
    textos["4.7 diferencias"] = (f"hib-als ndcg {vals['ndcg'][i['ro']] - vals['ndcg'][i['cf']]:.4f} | hib-tt ndcg "
                                 f"{vals['ndcg'][i['ro']] - vals['ndcg'][i['tt']]:.4f} | fu-als ndcg "
                                 f"{vals['ndcg'][i['fu']] - vals['ndcg'][i['cf']]:.4f}"
                                 f" | hib-tt frio {vals['hit_cold'][i['ro']] - vals['hit_cold'][i['tt']]:.4f} | hib-tt calido "
                                 f"{vals['hit_warm'][i['ro']] - vals['hit_warm'][i['tt']]:.4f}")
    textos["4.7 wilcoxon (semillas p<0,05)"] = (
        f"hib vs als ndcg {semillas_sig(r.p_ndcg_ro_vs_cf)} (max p {r.p_ndcg_ro_vs_cf.max():.1e}) | "
        f"hib vs als recall {semillas_sig(r.p_recall_ro_vs_cf)} | hib vs tt ndcg {semillas_sig(r.p_ndcg_ro_vs_tt)} "
        f"(min p {r.p_ndcg_ro_vs_tt.min():.3f}) | hib vs tt recall {semillas_sig(r.p_recall_ro_vs_tt)} | "
        f"fu vs als ndcg {semillas_sig(r.p_ndcg_fu_vs_cf)} (max p {r.p_ndcg_fu_vs_cf.max():.4f})")
    if "p_ndcg_ro_vs_sw" in r.columns:
        textos["4.7 wilcoxon (semillas p<0,05)"] += (
            f" | hib vs fusion ndcg {semillas_sig(r.p_ndcg_ro_vs_fu)} (max p {r.p_ndcg_ro_vs_fu.max():.1e}) | "
            f"hib vs conmutacion pura ndcg {semillas_sig(r.p_ndcg_ro_vs_sw)} (max p {r.p_ndcg_ro_vs_sw.max():.1e})")
    textos["4.7 bootstrap (semilla 42)"] = ic.round(4).to_string(index=False)
    if "ndcg_sw" in r.columns:
        epigrafe = ("Tabla 4.11. ALS, el Two-Tower y sus combinaciones en test (negativos muestreados, promedio de "
                    "cinco semillas). La fusión de percentiles promedia los percentiles de ambos modelos en todos los "
                    "libros, la conmutación pura asigna los libros sin historial al Two-Tower y el resto a ALS, y el "
                    "híbrido conmutado combina ambas estrategias. Las tres combinaciones se construyen con los mismos "
                    "modelos de las dos primeras filas. En negrita, el mejor valor de cada columna. "
                    "Elaboración propia.")
    else:  # resultados anteriores al 2026-11-08, sin la conmutación pura
        epigrafe = ("Tabla 4.11. ALS, el Two-Tower y sus dos combinaciones en test (negativos muestreados, promedio "
                    "de cinco semillas). La fusión de percentiles promedia los percentiles de ambos modelos en todos "
                    "los libros, mientras que el híbrido conmutado asigna cada libro a uno de ellos según su "
                    "historial. Ambas combinaciones se construyen con los mismos modelos de las dos primeras filas. "
                    "En negrita, el mejor valor de cada columna. Elaboración propia.")
    return md(epigrafe,
              ["Modelo", "NDCG@10", "Recall@10", "*Hit*@10 frío", "*Hit*@10 cálido"], filas)


# ---------------------------------------------------------------- 4.8
def _por_familia(d, columnas):
    """d indexado por nombre de tesis; columnas: [(col, fmt)] -> filas agrupadas por familia."""
    grupos = []
    for fam, mods in FAMILIAS:
        grupos.append((fam, [[m] + [fmt(d.loc[m], c) for c, fmt in columnas] for m in mods]))
    return agrupar(grupos)


def tabla_4_12(textos):
    full = pd.read_csv(RES / "metricas_completas_full.csv")
    full["modelo"] = full["modelo"].replace(NOMBRES)
    mae = pd.read_csv(RES / "tabla_maestra.csv")
    mae["modelo"] = mae["modelo"].replace(NOMBRES)
    d = full.set_index("modelo")[["ndcg@10_full", "recall@10_full"]].join(mae.set_index("modelo")[["ndcg@10"]])
    for c in d.columns:
        d[f"pos_{c}"] = d[c].rank(ascending=False, method="min").astype(int)
    best = {c: d[c].max() for c in ("ndcg@10_full", "recall@10_full", "ndcg@10")}

    def fmt(r, c):
        s = f"{f4(r[c])} ({int(r[f'pos_{c}'])})"
        return f"**{f4(r[c])}** ({int(r[f'pos_{c}'])})" if np.isclose(r[c], best[c]) else s
    filas = _por_familia(d, [("ndcg@10_full", fmt), ("recall@10_full", fmt), ("ndcg@10", fmt)])
    textos["4.8 posiciones"] = d.sort_values("ndcg@10_full", ascending=False).round(5).to_string()
    return md("Tabla 4.12. NDCG@10 y Recall@10 en catálogo completo (semilla 42), junto con el NDCG@10 con negativos "
              "muestreados (Tabla 4.1). Entre paréntesis, el puesto del modelo en la columna. En negrita, el mejor "
              "valor de cada columna. Elaboración propia.",
              ["Familia", "Modelo", "NDCG@10, catálogo completo", "Recall@10, catálogo completo",
               "NDCG@10, negativos muestreados"], filas)


def tabla_4_13(textos):
    f = RES / "catalogo_completo_por_modelo.csv"
    if not f.exists():
        return None
    m = pd.read_csv(f).set_index("modelo")
    # el content-based con atributos entra entre los cuatro primeros en catalogo
    # completo (2026-11-06): la tabla de la tesis tiene seis modelos, en este orden
    orden = ["ALS", "BPR-MF", "EASE", "Content-based", "Two-Tower", "Híbrido conmutado"]
    cols = ["ndcg@10_full", "recall@10_full", "hit@10_frio_full", "hit@10_calido_full", "proporcion_sin_historial_en_listas"]
    best = {c: mejor(m.loc[orden, c]) for c in cols[:4]}
    filas = []
    for i, mod in enumerate(orden):
        r = m.loc[mod]
        celdas = [f"**{f4(r[c])}**" if i in best[c] else f4(r[c]) for c in cols[:4]]
        filas.append([mod] + celdas + [pct(r[cols[4]])])
    p = pd.read_csv(RES / "catalogo_completo_pareado.csv")
    textos["4.8 catalogo completo, cinco modelos"] = m.round(4).to_string()
    textos["4.8 wilcoxon por pares"] = p.round(4).to_string(index=False)
    return md("Tabla 4.13. El híbrido conmutado, el *content-based*, BPR-MF y EASE, los cuatro modelos con mayor "
              "NDCG@10 en catálogo completo, junto con ALS y el Two-Tower (semilla 42): métricas de *ranking*, "
              "acierto en libros sin y con historial y proporción de libros sin historial en las listas "
              "recomendadas. Los modelos se entrenan nuevamente para esta comparación, por lo que sus valores pueden "
              "diferir de los de la Tabla 4.12, en particular en BPR-MF (sección 3.10). En negrita, el mejor valor "
              "de cada columna. Elaboración propia.",
              ["Modelo", "NDCG@10", "Recall@10", "*Hit*@10 frío", "*Hit*@10 cálido",
               "Libros sin historial en las listas"], filas)


# ---------------------------------------------------------------- 4.9
def tabla_4_14(textos):
    full = pd.read_csv(RES / "metricas_completas_full.csv")
    full["modelo"] = full["modelo"].replace(NOMBRES)
    d = full.set_index("modelo")
    filas = _por_familia(d, [("cobertura", lambda r, c: f4(r[c])), ("gini", lambda r, c: f4(r[c])),
                             ("novedad", lambda r, c: f"{r[c]:.2f}"), ("diversidad", lambda r, c: f4(r[c])),
                             ("serendipia", lambda r, c: f4(r[c]))])
    textos["4.9 composicion"] = d[["cobertura", "gini", "novedad", "diversidad", "serendipia"]].round(4).to_string()
    return md("Tabla 4.14. Métricas de composición de las listas en catálogo completo (semilla 42). Elaboración propia.",
              ["Familia", "Modelo", "Cobertura", "Gini", "Novedad", "Diversidad intra-lista", "Serendipia"], filas)


# ---------------------------------------------------------------- 4.10
def composicion_ventana_2024():
    """Lectores e interacciones de la ventana de robustez (misma construccion que el experimento 12)."""
    sys.path.insert(0, str(RAIZ))
    from src.data.splitting import robustness_split
    proc = RAIZ / "data" / "processed"
    if not (proc / "interacciones.parquet").exists():
        return "(necesita data/processed, que no se publica)"
    train, test = robustness_split(pd.read_parquet(proc / "interacciones.parquet"),
                                   train_hasta_anio=2023, test_anios=(2024, 2024))
    con_emb = set(pd.read_parquet(proc / "embeddings_resumen_index.parquet")["id_libro"])
    train, test = train[train["id_libro"].isin(con_emb)], test[test["id_libro"].isin(con_emb)]
    lectores = test["id_lector"].drop_duplicates()
    historial = train.groupby("id_lector").size()
    return (f"test: {len(test):,} interacciones, {len(lectores):,} lectores, {test['id_libro'].nunique():,} libros | "
            f"lectores sin historial {(~lectores.isin(historial.index)).mean():.4f} | interacciones sobre libros sin "
            f"historial {(~test['id_libro'].isin(set(train['id_libro']))).mean():.4f} | mediana del historial de los "
            f"lectores {lectores.map(historial).fillna(0).median():.1f}")


def tabla_4_15(textos):
    r = pd.read_csv(RES / "robustez_temporal.csv")
    modelos = [("ALS", "cf"), ("Two-Tower", "tt"), ("Híbrido conmutado", "ro")]
    metricas = ["ndcg", "recall", "cold", "warm"]
    vals = {m: [r[f"{m}_{k}"].mean() for _, k in modelos] for m in metricas}
    best = {m: mejor(vals[m]) for m in metricas}
    filas = [[et] + [f"**{f4(vals[m][i])}**" if i in best[m] else f4(vals[m][i]) for m in metricas]
             for i, (et, _) in enumerate(modelos)]
    textos["4.10 medias"] = pd.DataFrame(vals, index=[e for e, _ in modelos]).round(4).to_string()
    textos["4.10 composicion de la ventana"] = composicion_ventana_2024()
    textos["4.10 wilcoxon (semillas p<0,05)"] = (
        f"tt vs als {semillas_sig(r.p_tt_vs_cf)} | hib vs als {semillas_sig(r.p_ro_vs_cf)} | "
        f"hib vs tt {semillas_sig(r.p_ro_vs_tt)} | tt-als {vals['ndcg'][1] - vals['ndcg'][0]:.4f} | "
        f"hib-als {vals['ndcg'][2] - vals['ndcg'][0]:.4f} | hib-tt {vals['ndcg'][2] - vals['ndcg'][1]:.4f}")
    return md("Tabla 4.15. ALS, el Two-Tower y el híbrido conmutado en la ventana temporal adicional, con "
              "entrenamiento hasta 2023 y evaluación sobre 2024 (negativos muestreados, promedio de tres semillas). "
              "En negrita, el mejor valor de cada columna. Elaboración propia.",
              ["Modelo", "NDCG@10", "Recall@10", "*Hit*@10 frío", "*Hit*@10 cálido"], filas)


# ---------------------------------------------------------------- 4.11
def tabla_4_16(textos):
    c = pd.read_csv(RES / "costo_computacional.csv")
    c["modelo"] = c["modelo"].replace(NOMBRES)
    d = c.set_index("modelo")
    filas = _por_familia(d, [("fit_s", lambda r, col: coma(r[col], 1)),
                             ("inferencia_ms", lambda r, col: coma(r[col], 1)),
                             ("parametros", lambda r, col: entero(r[col])),
                             ("parametros_externos", lambda r, col: entero(r[col]) if r[col] else "—")])
    textos["4.11 costo"] = d[["fit_s", "inferencia_ms", "parametros", "parametros_externos"]].round(2).to_string()
    return md("Tabla 4.16. Costo computacional de cada modelo: tiempo de entrenamiento sobre el conjunto de "
              "entrenamiento completo, tiempo de inferencia por lector sobre el catálogo completo y cantidad de "
              "parámetros. En la popularidad, los métodos de vecindad y el *content-based*, que no tienen parámetros "
              "entrenables, se cuentan los valores que almacenan para puntuar. Parámetros externos: *embeddings* "
              "precalculados de los resúmenes y codificación del "
              "género, que el modelo no aprende. Elaboración propia.",
              ["Familia", "Modelo", "Entrenamiento (s)", "Inferencia por lector (ms)", "Parámetros aprendidos",
               "Parámetros externos"], filas)


def main():
    textos = {}
    tablas = [t(textos) for t in (tabla_4_5, tabla_4_6, tabla_4_7, tabla_4_8, tabla_4_9, tabla_4_10, tabla_4_11,
                                  tabla_4_12, tabla_4_13, tabla_4_14, tabla_4_15, tabla_4_16)]
    faltan = [f"Tabla 4.{i}" for i, t in zip(range(5, 17), tablas) if t is None]
    cuerpo = "\n\n".join(t for t in tablas if t is not None)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)  # informes/ no se versiona
    SALIDA.write_text("# Tablas del Capítulo 4 (secciones 4.4 a 4.11)\n\nGenerado por "
                      "experimentos/32_tablas_capitulo_4.py. No editar a mano.\n\n" + cuerpo + "\n", encoding="utf-8")
    for k, v in textos.items():
        print(f"\n== {k}\n{v}")
    print(f"\nGuardado en {SALIDA}" + (f" (faltan {', '.join(faltan)}: corre su experimento)" if faltan else ""))


if __name__ == "__main__":
    sys.exit(main())
