"""Por que el RMSE de los modelos de ranking no es comparable (2026-09-14).

La tabla maestra reporta RMSE 5.1631 para el Two-Tower de ranking y 6.5364
para Neural CF de ranking, contra 2.1950 de CF clasico. Leido ingenuamente eso
dice "el Two-Tower predice el rating 2.5 veces peor". Es una lectura
equivocada, y este script lo demuestra en vez de afirmarlo.

Argumento: la loss pairwise (BPR) solo penaliza que el positivo quede por
ENCIMA del negativo. Es invariante a cualquier transformacion monotona
creciente del score, asi que la escala de salida queda indeterminada -- el
modelo nunca recibio gradiente que la empujara hacia [1,10].

Prueba: se ajusta un mapa monotono score -> rating **usando solo train** y se
recalcula el RMSE en test. Como la transformacion es monotona, NO cambia ni
una posicion del ranking (para la afin con pendiente>0 es exacto; se verifica
igual empiricamente corriendo el evaluador completo). Si el RMSE cae a la
altura del resto de la tabla, queda demostrado que el numero original medía
escala, no calidad.

Dos calibraciones:
  - AFIN (a*s+b, minimos cuadrados): preserva el orden EXACTAMENTE si a>0.
  - ISOTONICA: el mejor mapa monotono posible, cota superior de lo que la
    calibracion sola puede lograr. Es monotona DEBIL (puede empatar scores
    distintos en tramos planos), asi que preserva el orden salvo empates.

Uso:  python experimentos/04_calibracion.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.config_final import cargar_datos, crear_modelo
from src.evaluation.evaluator import evaluate

SEED = 42


def scores_crudos(modelo, df, clave):
    """Score crudo por par (u,i) y mascara de pares puntuables.

    Se vectoriza en vez de llamar predict_rating fila por fila (son ~460k
    filas en train). Para el Two-Tower es el producto punto de los embeddings;
    para Neural CF hay que pasar por la red, en batch.
    """
    u = df["id_lector"].map(modelo.lector_idx)
    i = df["id_libro"].map(modelo.libro_idx)
    ok = (u.notna() & i.notna()).to_numpy()
    s = np.full(len(df), np.nan, dtype=np.float64)
    ui = u[ok].astype(int).to_numpy()
    ii = i[ok].astype(int).to_numpy()

    if clave == "two_tower":
        s[ok] = (modelo.user_embeddings[ui] * modelo.item_embeddings[ii]).sum(axis=1)
    else:
        pred = modelo.model.predict(
            [ui.reshape(-1, 1), ii.reshape(-1, 1)], batch_size=8192, verbose=0
        )
        s[ok] = pred.ravel()
    return s, ok


class Calibrado:
    """Envuelve un modelo de ranking y calibra SOLO predict_rating.

    `rank_topk` se delega sin tocar: es literalmente el mismo objeto y el mismo
    codigo, asi que cualquier metrica de ranking que devuelva el evaluador
    tiene que salir identica. Eso es justamente lo que se quiere demostrar.
    """

    def __init__(self, modelo, mapa, clave):
        self.modelo = modelo
        self.mapa = mapa
        self.clave = clave

    def fit(self, train, config=None):  # ya esta entrenado
        return self

    def rank_topk(self, id_lector, candidatos, k):
        return self.modelo.rank_topk(id_lector, candidatos, k)

    def predict_rating(self, id_lector, id_libro):
        m = self.modelo
        if id_lector not in m.lector_idx or id_libro not in m.libro_idx:
            return m.media_global  # el fallback ya esta en escala de rating
        if self.clave == "two_tower":
            s = float(
                m.user_embeddings[m.lector_idx[id_lector]]
                @ m.item_embeddings[m.libro_idx[id_libro]]
            )
        else:
            s = float(
                m.model.predict_on_batch(
                    [np.array([[m.lector_idx[id_lector]]]), np.array([[m.libro_idx[id_libro]]])]
                )[0, 0]
            )
        return float(self.mapa(s))


def correr(clave, train, test, universo):
    print(f"\n{'='*72}\n{clave}")
    t0 = time.time()
    modelo = crear_modelo(clave, seed=SEED)
    modelo.fit(train)
    print(f"  fit: {time.time()-t0:.0f}s")

    base = evaluate(modelo, test, universo, seed=SEED, train=train)
    print(f"  SIN CALIBRAR   rmse={base['rmse']:.4f}  mae={base['mae']:.4f}  "
          f"ndcg@10={base['ndcg@10']:.4f}")

    # --- ajuste del mapa: SOLO TRAIN ---
    s_tr, ok_tr = scores_crudos(modelo, train, clave)
    y_tr = train["rating"].to_numpy(dtype=np.float64)
    s, y = s_tr[ok_tr], y_tr[ok_tr]
    print(f"  ajuste sobre {ok_tr.sum():,}/{len(train):,} pares de train "
          f"(score crudo: min={s.min():.2f} max={s.max():.2f} media={s.mean():.2f})")

    a, b = np.polyfit(s, y, 1)
    print(f"  afin:  rating ~ {a:.4f} * score + {b:.4f}   (pendiente {'>' if a > 0 else '<='} 0)")
    iso = IsotonicRegression(out_of_bounds="clip", increasing=True).fit(s, y)

    filas = []
    for nombre, mapa in [("afin", lambda x: a * x + b), ("isotonica", lambda x: iso.predict([x])[0])]:
        t0 = time.time()
        r = evaluate(Calibrado(modelo, mapa, clave), test, universo, seed=SEED, train=train)
        igual = abs(r["ndcg@10"] - base["ndcg@10"]) < 1e-12 and abs(r["recall@10"] - base["recall@10"]) < 1e-12
        print(f"  {nombre.upper():<11s}   rmse={r['rmse']:.4f}  mae={r['mae']:.4f}  "
              f"ndcg@10={r['ndcg@10']:.4f}  recall@10={r['recall@10']:.4f}  "
              f"[ranking {'IDENTICO' if igual else '*** CAMBIO ***'}]  ({time.time()-t0:.0f}s)")
        filas.append({"modelo": clave, "calibracion": nombre, "rmse": r["rmse"], "mae": r["mae"],
                      "ndcg@10": r["ndcg@10"], "recall@10": r["recall@10"], "ranking_identico": igual})

    filas.insert(0, {"modelo": clave, "calibracion": "ninguna", "rmse": base["rmse"],
                     "mae": base["mae"], "ndcg@10": base["ndcg@10"],
                     "recall@10": base["recall@10"], "ranking_identico": True})
    return filas


def main():
    train, test, universo = cargar_datos(split="test", comun=True)
    print(f"PROTOCOLO COMUN -- train={len(train):,}  test={len(test):,}  universo={len(universo):,}")
    filas = []
    for clave in ["two_tower", "neural_cf_ranking"]:
        filas += correr(clave, train, test, universo)

    d = pd.DataFrame(filas)
    print(f"\n{'='*72}\n{d.to_string(index=False)}")
    salida = Path(__file__).resolve().parents[1] / "resultados" / "calibracion_ranking.csv"
    d.to_csv(salida, index=False)
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
