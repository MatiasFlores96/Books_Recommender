"""Compila TODAS las pruebas del Two-Tower en informes/pruebas_two_tower.md (2026-09-21).

Pedido del director: que la tesis muestre claramente todo lo que se probo sobre
el modelo propuesto, no solo la configuracion ganadora. Este script arma el
documento a partir de los CSV de resultados/, asi cada numero sale de un archivo
versionado y el documento se regenera si cambia algun resultado.

Que entra: toda prueba medida con el protocolo final (protocolo comun, sobre
validacion, sin fuga de criticas). Que NO entra: corridas invalidas. En
concreto, los ejes `l2` y `learning_rate` del experimento 06 y el `l2` del
tuning de regresion no tenian efecto (bugs corregidos el 2026-09-21); se
reportan sus mediciones validas del experimento 20. En el experimento 08, las
dos corridas de "regresion + categoricos" eran identicas en efecto y se
promedian.

Cada tabla declara su base: las pruebas se hicieron en momentos distintos,
contra la configuracion vigente en ese momento. Las conclusiones son relativas
a esa base.

Uso:  python experimentos/23_compilar_pruebas_two_tower.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "resultados"
SALIDA = Path(__file__).resolve().parents[1] / "informes" / "pruebas_two_tower.md"
RUIDO = 0.003


def f4(v):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"


def delta(v, base):
    return "—" if v is None or base is None or np.isnan(v) else f"{v - base:+.4f}"


def tabla(filas, columnas):
    """filas: lista de listas ya formateadas."""
    out = ["| " + " | ".join(columnas) + " |", "|" + "---|" * len(columnas)]
    out += ["| " + " | ".join(str(c) for c in f) + " |" for f in filas]
    return "\n".join(out)


def medias(csv, clave, orden=None, columnas=("ndcg@10", "recall@10", "hit_cold", "hit_warm")):
    d = pd.read_csv(RES / csv)
    cols = [c for c in columnas if c in d.columns]
    m = d.groupby(clave, sort=False)[cols].mean()
    n = d.groupby(clave, sort=False).size() if "seed" in d.columns else None
    if orden:
        m = m.loc[[o for o in orden if o in m.index]]
    return m, n


def seccion_arquitectura():
    m, n = medias("revalidacion_negativos.csv", "config")
    filas = []
    base = m.loc["hibrida (config final)", "ndcg@10"]
    nombres = {"hibrida (config final)": "**ID + contenido (la del modelo)**",
               "solo-ID (sin contenido)": "solo ID (sin contenido)",
               "solo-contenido (sin ID)": "solo contenido (sin ID)"}
    for k, et in nombres.items():
        r = m.loc[k]
        filas.append([et, f4(r["ndcg@10"]), delta(r["ndcg@10"], base) if k != "hibrida (config final)" else "base",
                      f4(r["recall@10"]), f4(r["hit_cold"]), f4(r["hit_warm"])])
    return f"""## 1. Arquitectura: qué ve la torre del libro

Experimento 07, {int(n.iloc[0])} semillas. Base: la configuración vigente (resumen + género + autor + editorial).

{tabla(filas, ["Torre del libro", "NDCG@10", "Δ", "Recall@10", "Hit frío", "Hit cálido"])}

**Lectura.** Las dos mitades aportan cosas distintas: el ID da el mejor hit cálido (0,2242) pero es ciego en frío; el contenido resuelve el frío pero pierde precisión en cálido. Juntas superan a cada una por separado, y el hit frío de la combinación (0,1689) supera incluso al de la torre de solo contenido (0,1160): el ID, apagado a veces durante el entrenamiento (`cs_drop`), obliga al contenido a aprender una representación mejor. Es complementariedad, no superposición.
"""


def seccion_contenido():
    filas = []
    # 03: fuente de contenido (1 seed)
    t = pd.read_csv(RES / "tuning_two_tower.csv")
    b3 = t.loc[t.parametro == "(config actual)", "ndcg@10"].iloc[0]
    amb = t.loc[(t.parametro == "content_source") & (t.valor == "ambos"), "ndcg@10"].iloc[0]
    filas.append(["03", "resumen (base)", "1", f4(b3), "base", "—", "—", "base"])
    filas.append(["03", "resumen + críticas (promedio de críticas por libro)", "1", f4(amb), delta(amb, b3), "—", "—", "no"])
    # 05: criticas por polaridad (3 seeds)
    m5, n5 = medias("features_nuevas.csv", "config")
    b5 = m5.loc["base (autor, resumen)", "ndcg@10"]
    filas.append(["05", "resumen (base)", str(int(n5.iloc[0])), f4(b5), "base",
                  f4(m5.loc["base (autor, resumen)", "hit_cold"]), f4(m5.loc["base (autor, resumen)", "hit_warm"]), "base"])
    for k, et in [("criticas polaridad", "críticas separadas por polaridad (en lugar del resumen)"),
                  ("resumen + crit. polaridad", "resumen + críticas por polaridad")]:
        r = m5.loc[k]
        filas.append(["05", et, str(int(n5.loc[k])), f4(r["ndcg@10"]), delta(r["ndcg@10"], b5),
                      f4(r["hit_cold"]), f4(r["hit_warm"]), "no"])
    # 18: ventana de contexto
    m18, n18 = medias("ventana_de_contexto.csv", "ventana")
    b18 = m18.loc["128 (actual)", "ndcg@10"]
    filas.append(["18", "resumen, primeros 128 tokens (base)", str(int(n18.iloc[0])), f4(b18), "base",
                  f4(m18.loc["128 (actual)", "hit_cold"]), f4(m18.loc["128 (actual)", "hit_warm"]), "base"])
    r = m18.loc["512"]
    filas.append(["18", "resumen completo (512 tokens)", str(int(n18.loc["512"])), f4(r["ndcg@10"]),
                  delta(r["ndcg@10"], b18), f4(r["hit_cold"]), f4(r["hit_warm"]), "no"])
    # 19: sentimiento escalar
    m19, n19 = medias("sentimiento_escalar.csv", "config")
    b19 = m19.loc["base (config final)", "ndcg@10"]
    filas.append(["19", "base", str(int(n19.iloc[0])), f4(b19), "base",
                  f4(m19.loc["base (config final)", "hit_cold"]), f4(m19.loc["base (config final)", "hit_warm"]), "base"])
    r = m19.loc["+ sentimiento escalar"]
    filas.append(["19", "+ sentimiento de las críticas como escalar", str(int(n19.loc["+ sentimiento escalar"])),
                  f4(r["ndcg@10"]), delta(r["ndcg@10"], b19), f4(r["hit_cold"]), f4(r["hit_warm"]), "no"])
    return f"""## 2. Contenido del libro: resumen y críticas (H4)

{tabla(filas, ["Exp.", "Variante", "Semillas", "NDCG@10", "Δ", "Hit frío", "Hit cálido", "¿Se adopta?"])}

**Lectura.** Ninguna forma de incorporar las críticas mejora al resumen editorial. El patrón es el mismo en todas: las críticas mejoran el hit **cálido** y hunden el **frío**. La razón es estructural y está medida: un libro sin interacciones en entrenamiento tampoco puede tener críticas en entrenamiento, así que ninguno de los 2.516 libros fríos de test tiene una crítica utilizable. La señal existe donde no hace falta y falta donde haría falta. Leer el resumen completo (512 tokens en vez de 128) no cambia el resultado: lo que el modelo extrae del texto es una señal gruesa.
"""


def seccion_atributos():
    filas = []
    t = pd.read_csv(RES / "tuning_two_tower.csv")
    b3 = t.loc[t.parametro == "(config actual)", "ndcg@10"].iloc[0]
    for p, v, et in [("use_genero", "False", "sin género"), ("use_autor", "False", "sin autor")]:
        x = t.loc[(t.parametro == p) & (t.valor == v), "ndcg@10"].iloc[0]
        filas.append(["03", et, "1", f4(x), delta(x, b3), "—", "no (se conserva)"])
    m5, n5 = medias("features_nuevas.csv", "config")
    b5 = m5.loc["base (autor, resumen)", "ndcg@10"]
    filas.append(["05", "autor (base)", str(int(n5.iloc[0])), f4(b5), "base",
                  f4(m5.loc["base (autor, resumen)", "hit_cold"]), "base"])
    for k, et, dec in [("sin categoricos", "sin categóricos", "no"),
                       ("solo editorial", "editorial en lugar de autor", "no"),
                       ("autor + editorial", "**autor + editorial**", "**sí**")]:
        r = m5.loc[k]
        filas.append(["05", et, str(int(n5.loc[k])), f4(r["ndcg@10"]), delta(r["ndcg@10"], b5), f4(r["hit_cold"]), dec])
    t6 = pd.read_csv(RES / "tuning_tt_nunca_tuneados.csv")
    b6 = t6.loc[t6.parametro == "(config actual)", "ndcg@10"].iloc[0]
    conf = pd.read_csv(RES / "tuning_tt_confirmacion.csv")
    for p in ["cat_drop", "cat_dim"]:
        for _, r in t6[t6.parametro == p].iterrows():
            dec = "no"
            if p == "cat_dim" and str(r.valor) == "64":
                g = conf[(conf.parametro == "cat_dim")]
                dec = f"no (confirmación: {int((g.delta > 0).sum())}/{len(g)} semillas)"
            nombre = {"cat_drop": "dropout de los categóricos", "cat_dim": "dimensión de autor y editorial"}[p]
            filas.append(["06", f"{nombre} = {r.valor}", "1", f4(r["ndcg@10"]), delta(r["ndcg@10"], b6),
                          f4(r.hit_cold), dec])
    return f"""## 3. Atributos del libro: género, autor y editorial

{tabla(filas, ["Exp.", "Variante", "Semillas", "NDCG@10", "Δ", "Hit frío", "¿Se adopta?"])}

**Lectura.** El autor es el atributo más valioso: sacarlo cuesta 0,017 de NDCG. Tiene sentido: el 65,6 % de las filas frías de test son de un autor que ya aparece en entrenamiento, de modo que el modelo conoce su "perfil" aunque el libro sea nuevo. La editorial suma poco sobre el autor (casi siempre coinciden), pero llega a los libros de autores nuevos: el 96,4 % de las filas frías tiene una editorial conocida. Sacar el género cuesta poco (0,0035, apenas por encima del ruido y con una sola semilla): se conserva porque no tiene costo y cubre todos los libros. Apagar los categóricos durante el entrenamiento (como se hace con el ID) no ayuda: el frío cae de forma monótona.
"""


def seccion_usuario():
    m, n = medias("revalidacion_negativos.csv", "config")
    base = m.loc["hibrida (config final)", "ndcg@10"]
    filas = [["solo ID del lector (la del modelo)", f4(base), "base",
              f4(m.loc["hibrida (config final)", "hit_cold"]), f4(m.loc["hibrida (config final)", "hit_warm"])]]
    for k, et in [("torre usuario = items", "ID + promedio del contenido de lo que leyó"),
                  ("torre usuario = texto propio", "ID + promedio de lo que escribió en sus críticas")]:
        r = m.loc[k]
        filas.append([et, f4(r["ndcg@10"]), delta(r["ndcg@10"], base), f4(r["hit_cold"]), f4(r["hit_warm"])])
    return f"""## 4. Torre del lector

Experimento 07, {int(n.iloc[0])} semillas.

{tabla(filas, ["Torre del lector", "NDCG@10", "Δ", "Hit frío", "Hit cálido"])}

**Lectura.** Darle al lector un perfil de contenido empeora el modelo. El ID ya captura sus preferencias a partir de lo que leyó, y el promedio de contenido agrega una señal más ruidosa sobre lo mismo. Lo que escribió en sus críticas tampoco agrega información nueva.
"""


def seccion_entrenamiento():
    filas = []
    t = pd.read_csv(RES / "tuning_two_tower.csv")
    b3 = t.loc[t.parametro == "(config actual)", "ndcg@10"].iloc[0]
    nombres = {"n_negativos": "negativos por positivo", "emb_dim": "dimensión de los vectores",
               "cs_drop": "cs_drop (apagado del ID)", "epochs": "épocas"}
    base03 = {"n_negativos": 8, "emb_dim": 128, "cs_drop": 0.3, "epochs": 5}
    for p, et in nombres.items():
        filas.append(["03", f"{et}: {base03[p]} (base)", "1", f4(b3), "base", "—", "base"])
        for _, r in t[t.parametro == p].iterrows():
            dec = "**sí**" if (p == "epochs" and str(r.valor) == "10") else "no"
            filas.append(["03", f"{et}: {r.valor}", "1", f4(r["ndcg@10"]), delta(r["ndcg@10"], b3), "—", dec])
    t6 = pd.read_csv(RES / "tuning_tt_nunca_tuneados.csv")
    b6 = t6.loc[t6.parametro == "(config actual)", "ndcg@10"].iloc[0]
    n6 = {"batch_size": "tamaño de lote", "lr_schedule": "tasa con calentamiento y decaimiento",
          "num_hard_negatives": "negativos difíciles"}
    filas.append(["06", "base", "1", f4(b6), "base", "—", "base"])
    for p, et in n6.items():
        for _, r in t6[t6.parametro == p].iterrows():
            filas.append(["06", f"{et}: {r.valor}", "1", f4(r["ndcg@10"]), delta(r["ndcg@10"], b6),
                          f4(r.hit_cold), "no"])
    d20 = pd.read_csv(RES / "revision_modelos_tt.csv")
    v = d20[d20.split == "validation"]
    barr = v[v.fase == "barrido"].set_index("config")
    b20 = barr.loc["(config final)", "ndcg@10"]
    filas.append(["20", "l2 = 0, tasa 0,001 (base)", "1", f4(b20), "base", f4(barr.loc["(config final)", "hitrate@10_cold"]), "base"])
    conf = v[v.fase == "confirmacion"]
    for c in ["l2=1e-05", "l2=0.0001", "l2=0.001", "learning_rate=0.0003", "learning_rate=0.003", "learning_rate=0.01"]:
        r = barr.loc[c]
        dec = "no"
        if c == "l2=1e-05":
            bases = conf[conf.config == "(config final)"].set_index("seed")["ndcg@10"]
            bases.loc[42] = b20
            var = conf[conf.config == c].set_index("seed")["ndcg@10"]
            d = (var - bases.reindex(var.index))
            dec = f"**sí** ({int((d > 0).sum())}/{len(d)} semillas, {d.mean():+.4f})"
        et = c.replace("learning_rate=", "tasa de aprendizaje: ").replace("l2=", "regularización l2: ")
        filas.append(["20", et, "1", f4(r["ndcg@10"]), delta(r["ndcg@10"], b20), f4(r["hitrate@10_cold"]), dec])
    return f"""## 5. Entrenamiento: hiperparámetros

{tabla(filas, ["Exp.", "Variante", "Semillas", "NDCG@10", "Δ", "Hit frío", "¿Se adopta?"])}

**Lectura.** Solo dos cambios superaron el ruido entre corridas (~{RUIDO:.3f}) y se confirmaron: entrenar 10 épocas en lugar de 5, y una regularización l2 suave (1e-5), que cambia algo de acierto en libros fríos por acierto en cálidos. La tasa de aprendizaje por defecto (0,001) resultó la mejor de las probadas. Ni los negativos difíciles, ni el calentamiento de la tasa, ni cambiar el tamaño de lote mejoran. Que la mayoría de los ejes no se mueva es un resultado en sí: el modelo no estaba subajustado en ninguno de ellos.
"""


def seccion_objetivo():
    d = pd.read_csv(RES / "objetivo_controlado.csv")
    d["config"] = d["config"].replace({"reg + cats (l2=0.001)": "reg + cats",
                                       "reg + cats (l2=0.0, CONTROL)": "reg + cats"})
    m = d.groupby("config", sort=False)[["ndcg@10", "rmse", "recall@10", "hit_cold"]].mean()
    et = {"reg (config actual, sin cats)": "regresión, sin categóricos",
          "reg + cats": "regresión, con categóricos",
          "rank + cats (l2=0.0) = final": "**ranking (BPR), con categóricos**"}
    filas = [[et[k], f4(r["ndcg@10"]), f4(r["recall@10"]), f4(r["hit_cold"]), f4(r["rmse"])]
             for k, r in m.iterrows() if k in et]
    d20 = pd.read_csv(RES / "revision_modelos_ttr.csv")
    r20 = d20.groupby("config", sort=False)["rmse"].mean()
    filas_l2 = [[c.replace("(config final)", "l2 = 0 (base)").replace("l2=", "l2 = "), f4(v)] for c, v in r20.items()]
    return f"""## 6. Objetivo de entrenamiento: predecir la nota o ordenar

Experimento 08: la misma arquitectura entrenada con los dos objetivos.

{tabla(filas, ["Variante", "NDCG@10", "Recall@10", "Hit frío", "RMSE"])}

La variante de ranking no predice notas (su salida no está en la escala 1-10), por eso su RMSE no es comparable. Medido aparte (experimento 08), el objetivo de entrenamiento explica cerca del 88 % de la diferencia de NDCG entre las dos variantes; el resto es arquitectura.

Regularización de la variante de regresión (experimento 20, selección por RMSE):

{tabla(filas_l2, ["Variante", "RMSE"])}

**Lectura.** Ordenar y predecir la nota son tareas distintas: el mismo modelo, entrenado para ordenar, es mucho mejor ordenando, y el que se entrena para predecir la nota queda muy por detrás en ranking aunque su RMSE sea bueno. La regresión rinde mejor sin regularización.
"""


def seccion_calibracion():
    d = pd.read_csv(RES / "calibracion_ranking.csv")
    d = d[d.modelo == "two_tower"]
    filas = [[r.calibracion, f4(r.rmse), f4(r.mae), f4(r["ndcg@10"]), "sí" if r.ranking_identico else "no"]
             for _, r in d.iterrows()]
    return f"""## 7. ¿El RMSE alto del Two-Tower de ranking es error o escala?

Experimento 04: recalibrar la salida del modelo final (test) sin tocar el orden.

{tabla(filas, ["Calibración", "RMSE", "MAE", "NDCG@10", "¿Ranking idéntico?"])}

**Lectura.** Una transformación lineal de la salida baja el RMSE de más de 5 a 2,31 sin mover una sola posición del ranking: la mayor parte de ese error es escala, no calidad. Lo que queda (2,31 contra 2,20 de SVD) sí es real: ordenar bien no implica estimar bien la magnitud de la nota.
"""


def seccion_router():
    d = pd.read_csv(RES / "umbral_router.csv")
    m = d.groupby("umbral", sort=False)["ndcg@10"].mean()
    # nombres de la tesis (2026-09-24): CF -> ALS, router -> hibrido conmutado
    nombres = {"CF solo": "ALS solo"}
    filas = [[nombres.get(k, k) if isinstance(k, str) and not k.isdigit() else f"umbral = {k}", f4(v)]
             for k, v in m.items()]
    return f"""## 8. Umbral del híbrido conmutado

Experimento 11 (validación, 3 semillas): los libros con hasta *umbral* interacciones en entrenamiento se ordenan con el Two-Tower; el resto, con ALS.

{tabla(filas, ["Variante", "NDCG@10"])}

**Lectura.** La curva es plana en un rango amplio: el máximo (umbral 30) supera al umbral adoptado (10) por menos que el ruido. Con el umbral mínimo posible (solo los libros sin ninguna interacción) ya se obtiene la mayor parte de la ganancia del híbrido sobre ALS: la ganancia no depende de afinar el umbral, sino de separar el caso estructural de los libros sin historia.
"""


def seccion_hibrido():
    # 2026-09-23: la mezcla del experimento 07 usaba el content-based que
    # ordenaba por nota predicha; se repitio con el de la configuracion final
    # (experimento 26). Solo se reporta esta.
    d = pd.read_csv(RES / "mezcla_lineal_cf_cb.csv")
    m = d.groupby("alpha").mean(numeric_only=True)
    filas = [[f"{a:.1f}", f4(r["ndcg@10"]), f4(r["hitrate@10_cold"]), f4(r["hitrate@10_warm"])]
             for a, r in m.iterrows()]
    return f"""## 9. Otra forma de combinar: mezcla lineal de ALS y contenido

Experimento 26 (validación, {d.seed.nunique()} semillas), con el content-based de la configuración final (similitud al perfil del lector): puntaje = α · ALS + (1 − α) · content-based, con los dos puntajes normalizados por lector. α = 1 es ALS puro; α = 0, content-based puro.

{tabla(filas, ["α", "NDCG@10", "Hit frío", "Hit cálido"])}

**Lectura.** Ninguna mezcla supera a ALS solo: la mejor (α = 0,9) empata con él. Y en cuanto ALS entra en la mezcla, el hit frío cae al nivel de ALS: un libro sin historia recibe el peor puntaje posible de la parte de ALS y queda al fondo de la lista. Promediar los dos puntajes no aprovecha la complementariedad. Aprovecharla exige asignar cada libro al modelo que le corresponde (el híbrido conmutado) o aprender la combinación dentro de un mismo modelo (el Two-Tower).
"""


def main():
    partes = [
        "# Todas las pruebas del Two-Tower",
        "",
        "Todo lo que se probó sobre el modelo propuesto, no solo la configuración ganadora. "
        "Cada prueba se midió en **validación** (entrenamiento hasta 2022, evaluación 2023-24), "
        "con el protocolo común, y se eligió por NDCG@10 (RMSE en la variante de regresión). "
        f"El ruido entre corridas del mismo modelo es de ~{RUIDO:.3f}: una mejora menor que eso no se adopta, "
        "y una mayor se confirma con 3 semillas antes de adoptarla.",
        "",
        "Las pruebas se hicieron en distintos momentos, cada una contra la configuración vigente en ese momento; "
        "por eso cada tabla muestra su propia base. Las conclusiones son relativas a esa base.",
        "",
        "**Configuración final:** resumen editorial (embedding multilingüe) + género + autor + editorial en la torre "
        "del libro, con el ID apagado el 30 % del entrenamiento (`cs_drop`); solo el ID en la torre del lector; "
        "vectores de 128 dimensiones; pérdida BPR con 8 negativos por positivo; 10 épocas; l2 = 1e-5.",
        "",
        seccion_arquitectura(), seccion_contenido(), seccion_atributos(), seccion_usuario(),
        seccion_entrenamiento(), seccion_objetivo(), seccion_calibracion(), seccion_router(), seccion_hibrido(),
        "---",
        "",
        "*Generado por `experimentos/23_compilar_pruebas_two_tower.py` a partir de los CSV de `resultados/`.*",
    ]
    SALIDA.parent.mkdir(exist_ok=True)
    SALIDA.write_text("\n".join(partes), encoding="utf-8")
    print(f"Guardado en {SALIDA}")


if __name__ == "__main__":
    main()
