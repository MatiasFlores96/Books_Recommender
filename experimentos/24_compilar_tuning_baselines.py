"""Compila el tuning de TODAS las baselines en informes/tuning_baselines.md (2026-09-21).

El complemento de 23_compilar_pruebas_two_tower.py: muestra que cada baseline se
tuneo con el mismo protocolo que el modelo propuesto (validacion, barrido
coordenada a coordenada, RMSE para los que predicen la nota y NDCG@10 para los
que ordenan), con rondas adicionales donde el optimo quedaba en el borde de la
grilla. Es la respuesta a la critica de Ferrari Dacrema et al. (2019): baselines
subtuneadas que hacen parecer bueno a cualquier modelo nuevo.

Todo sale de los CSV de resultados/ (tuning_<modelo>*.csv y revision_modelos_*.csv).

Uso:  python experimentos/24_compilar_tuning_baselines.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "resultados"
SALIDA = Path(__file__).resolve().parents[1] / "informes" / "tuning_baselines.md"


NOMBRES = {
    "m": "m (peso del prior)", "k": "vecinos (k)", "shrink": "shrink",
    "als_factors": "factores", "als_regularization": "regularización", "als_iterations": "iteraciones",
    "als_alpha": "alpha (peso de la confianza)", "svd_factors": "factores", "svd_reg_all": "regularización",
    "svd_epochs": "épocas", "svd_lr": "tasa de aprendizaje", "n_factors": "factores",
    "reg_all": "regularización", "n_epochs": "épocas", "lr_all": "tasa de aprendizaje",
    "reg_pu": "regularización del lector", "reg_qi": "regularización del libro", "biased": "con sesgos",
    "factors": "factores", "learning_rate": "tasa de aprendizaje", "regularization": "regularización",
    "iterations": "iteraciones", "lambda_": "λ", "valores": "valores de la matriz", "epochs": "épocas",
    "l2": "regularización l2", "content_source": "fuente de contenido", "ranking": "ordenar por",
}


def nombre(parametro: str) -> str:
    """'als_alpha=3.0, als_factors=20' -> 'alpha (peso de la confianza) = 3.0, factores = 20'."""
    if "=" not in parametro:
        return NOMBRES.get(parametro, parametro)
    partes = []
    for par in parametro.split(", "):
        k, v = par.split("=", 1)
        partes.append(f"{NOMBRES.get(k, k)} = {v}")
    return ", ".join(partes)


def tabla(filas, columnas):
    out = ["| " + " | ".join(columnas) + " |", "|" + "---|" * len(columnas)]
    out += ["| " + " | ".join(str(c) for c in f) + " |" for f in filas]
    return "\n".join(out)


def filas_03(ronda, archivo, metrica, solo=None, excluir=()):
    """Filas de un CSV de 03_tuning: (config actual) y un parametro por fila."""
    d = pd.read_csv(RES / archivo)
    if solo:
        d = d[(d.parametro == "(config actual)") | d.parametro.str.startswith(solo)]
    d = d[~d.parametro.isin(excluir)]
    filas = []
    for _, r in d.iterrows():
        es_base = r.parametro == "(config actual)"
        filas.append([ronda, "punto de partida" if es_base else nombre(r.parametro), "—" if es_base else r.valor,
                      f"{r[metrica]:.4f}", "base" if es_base else f"{r.mejora:+.4f}"])
    return filas


def filas_revision(ronda, archivo, metrica="ndcg@10"):
    """Barrido de 20_revision_de_modelos (config en una sola columna)."""
    d = pd.read_csv(RES / archivo)
    d = d[(d.fase == "barrido") & (d.split == "validation")]
    base = d.loc[d.config == "(config final)", metrica].iloc[0]
    filas = []
    for _, r in d.iterrows():
        es_base = r.config == "(config final)"
        signo = -1 if metrica == "rmse" else 1
        filas.append([ronda, "punto de partida" if es_base else nombre(r.config.replace(" ", ", ")), "—",
                      f"{r[metrica]:.4f}", "base" if es_base else f"{signo * (r[metrica] - base):+.4f}"])
    return filas


MODELOS = [
    ("Popularidad", "ndcg@10", "m = 2000",
     [filas_03("1", "tuning_popularity.csv", "ndcg@10")],
     "El m del punto de partida (20) era un valor por defecto nunca tuneado: con m = 2000 el NDCG sube de "
     "0,381 a 0,439. A partir de 2000 la curva se aplana (hasta 10000 la diferencia es ruido); se toma el menor."),
    ("Item-kNN", "ndcg@10", "k = 2000, shrink = 1000",
     [filas_03("1", "tuning_item_knn.csv", "ndcg@10")],
     "Todas las variaciones quedan dentro de ±0,0015: la configuración está en una meseta y ningún eje queda en el borde."),
    ("User-kNN", "ndcg@10", "k = 300, shrink = 1000",
     [filas_03("1", "tuning_user_knn_ronda1.csv", "ndcg@10"), filas_03("2", "tuning_user_knn.csv", "ndcg@10")],
     "El shrink importa: con pocos lectores en común, dos lectores parecen idénticos sin él. Pocos vecinos (100) "
     "pierden mucho. La ronda 2 confirma que k = 300 y shrink = 1000 son un óptimo interior."),
    ("CF clásico: ALS (ordena)", "ndcg@10", "10 factores, regularización 0,05, 15 iteraciones, alpha = 1",
     [filas_03("1", "tuning_cf_classic.csv", "ndcg@10", solo="als_"), filas_revision("2", "revision_modelos_als.csv")],
     "Pocos factores rinden mejor: con esta sparsity, más factores sobreajustan. La ronda 2 barre el peso de la "
     "confianza (alpha) junto con los factores, dos ejes que la primera no tocaba: nada supera a la configuración "
     "elegida, y 5 factores (el borde inferior) empeora."),
    ("CF clásico: SVD (predice la nota)", "rmse", "20 factores, regularización 0,1, 20 épocas, tasa 0,005",
     [filas_03("1", "tuning_cf_classic_rmse_ronda1.csv", "rmse"), filas_03("2", "tuning_cf_classic_rmse.csv", "rmse")],
     "Plano en factores y regularización; más épocas o una tasa mayor empeoran (sobreajusta). El SVD está bien "
     "tuneado, y aun así BaselineOnly, sin factores, predice la nota mejor (ver abajo)."),
    ("PMF", "rmse", "20 factores, 100 épocas, regularización 0,3",
     [filas_03("1", "tuning_pmf_ronda1.csv", "rmse"), filas_03("2", "tuning_pmf_ronda2.csv", "rmse"),
      filas_03("3", "tuning_pmf.csv", "rmse")],
     "Con pocas épocas no converge: de 20 a 100 el RMSE baja de 2,10 a 1,89, y más allá de 100 ya no cambia. "
     "Más factores empeoran. Tres rondas porque el óptimo quedaba en el borde de la grilla."),
    ("NMF", "rmse", "30 factores, 100 épocas, regularización 0,4 y 0,4, **sin sesgos**",
     [filas_03("1", "tuning_nmf_ronda1.csv", "rmse"), filas_03("2", "tuning_nmf_ronda2.csv", "rmse"),
      filas_03("3", "tuning_nmf.csv", "rmse")],
     "El punto de partida (los valores por defecto de surprise) era malo: más factores, más épocas y más "
     "regularización bajan el RMSE de 2,14 a 1,82. Con sesgos da el mejor valor con la semilla del barrido, pero "
     "verificado con 3 semillas es inestable: una diverge (RMSE 1,816 / 2,258 / 1,816). Sin sesgos es estable "
     "(1,8815 ± 0,0003) y mejor en promedio, así que se elige sin sesgos, que además es el NMF canónico. Con 50 "
     "factores diverge."),
    ("BPR-MF", "ndcg@10", "64 factores, tasa 0,005, regularización 0,01, 100 iteraciones",
     [filas_03("1", "tuning_bpr_mf_ronda1.csv", "ndcg@10"), filas_03("2", "tuning_bpr_mf.csv", "ndcg@10")],
     "La tasa por defecto (0,01) era algo alta; con 0,005 mejora apenas, y con más iteraciones sobreajusta. Queda "
     "lejos de ALS: con la misma pérdida que el Two-Tower pero sin contenido, rinde bastante menos que él."),
    ("EASE", "ndcg@10", "λ = 2500, datos binarios",
     [filas_03("1", "tuning_ease.csv", "ndcg@10")],
     "Una regularización fuerte rinde mejor, coherente con la sparsity; 2500 es un óptimo interior. Usar la nota "
     "como valor de la matriz empeora mucho (−0,038): EASE funciona con datos implícitos, leyó o no leyó."),
    ("Neural CF (ranking)", "ndcg@10", "5 épocas, sin regularización",
     [filas_03("1", "tuning_neural_cf_ranking.csv", "ndcg@10")],
     "Más épocas sobreajustan y la regularización empeora."),
    ("Neural CF (regresión)", "rmse", "20 épocas, regularización 0,01",
     [filas_03("1", "tuning_neural_cf_regression.csv", "rmse")],
     "La configuración es un óptimo interior en épocas y en regularización."),
    ("Content-based", "ndcg@10", "resumen editorial, ordenando por similitud al perfil del lector",
     [filas_03("1", "tuning_content_based.csv", "ndcg@10"), filas_revision("2", "revision_modelos_cb.csv")],
     "El resumen supera a las fuentes con críticas. Ordenar por similitud al perfil del lector, en lugar de por "
     "nota predicha, mejora +0,049 (confirmado en 3 de 3 semillas)."),
]


def main():
    partes = [
        "# Tuning de las baselines",
        "",
        "Cada baseline se ajustó con **el mismo protocolo que el modelo propuesto**: en validación "
        "(entrenamiento hasta 2022, evaluación 2023-24), con barridos de un parámetro a la vez alrededor de un "
        "punto de partida, eligiendo por RMSE los modelos que predicen la nota y por NDCG@10 los que ordenan. "
        "Cuando el mejor valor quedaba en el borde de lo probado, se hizo otra ronda extendiendo la grilla. Así, "
        "ninguna baseline queda en desventaja por falta de ajuste, que es la crítica central de Ferrari Dacrema et al. "
        "(2019) a buena parte de la literatura.",
        "",
        "En las tablas, Δ es la mejora respecto del punto de partida de cada ronda (positivo = mejor, también "
        "para RMSE). Una ronda arranca desde lo mejor de la anterior.",
        "",
    ]
    for nombre, metrica, final, rondas, lectura in MODELOS:
        filas = [f for r in rondas for f in r]
        partes += [f"## {nombre}", "",
                   tabla(filas, ["Ronda", "Parámetro", "Valor", "RMSE" if metrica == "rmse" else "NDCG@10", "Δ"]),
                   "", f"**Configuración elegida:** {final}.", "", f"**Lectura.** {lectura}", ""]
    partes += [
        "## BaselineOnly",
        "",
        "Sin tuning: media global más un sesgo por lector y otro por libro, estimados por ALS con la regularización "
        "por defecto de `surprise`. Es la referencia de cuánto de la nota se explica sin personalizar la "
        "interacción. **Resultado notable:** predice la nota mejor que SVD, PMF y NMF (RMSE 1,7989 en "
        "validación, contra 1,8089 del SVD). Con esta sparsity (el libro típico tiene 2 puntuaciones), unos "
        "sesgos fuertemente regularizados predicen mejor que cualquier factorización.",
        "",
        "## Aleatorio",
        "",
        "Sin parámetros: devuelve los candidatos en orden aleatorio. Es el piso contra el que se lee cualquier otro "
        "modelo.",
        "",
        "---",
        "",
        "*Generado por `experimentos/24_compilar_tuning_baselines.py` a partir de los CSV de `resultados/`.*",
    ]
    SALIDA.parent.mkdir(exist_ok=True)
    SALIDA.write_text("\n".join(partes), encoding="utf-8")
    print(f"Guardado en {SALIDA}")


if __name__ == "__main__":
    main()
