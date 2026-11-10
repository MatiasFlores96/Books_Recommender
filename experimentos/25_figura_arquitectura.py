"""Figura 3.2 de la tesis: diagrama de la arquitectura del Two-Tower (2026-09-23).

No sale de datos: dibuja la arquitectura de src/models/two_tower.py con la
configuracion final de src/config_final.py (emb_dim=128, cs_drop=0.3,
autor y editorial de 32, resumen de 768 + genero one-hot de 19). Si cambia
la arquitectura, hay que actualizar las cajas a mano.

Uso:  python experimentos/25_figura_arquitectura.py
Salida: informes/figuras/figura_3_2_two_tower.png (300 dpi) y .svg
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SALIDA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "informes" / "figuras"
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["svg.fonttype"] = "none"

# paleta sobria, en la línea de la figura de la tesis anterior
LECTOR = ("#e2efda", "#548235")   # relleno, borde
LIBRO = ("#deebf7", "#2e75b6")
ENTRADA = ("#ffffff", "#7f7f7f")
DROP = ("#fbe5d6", "#c55a11")
SALIDA_C = ("#f2f2f2", "#404040")
TEXTO = "#1a1a1a"

fig, ax = plt.subplots(figsize=(10, 6.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 66)
ax.axis("off")


def caja(x, y, w, h, texto, colores, tam=11, negrita=False):
    relleno, borde = colores
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                linewidth=1.2, edgecolor=borde, facecolor=relleno))
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=tam, color=TEXTO,
            fontweight="bold" if negrita else "normal", linespacing=1.25)
    return (x, y, w, h)


def flecha(x0, y0, x1, y1, color="#595959"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, shrinkA=0, shrinkB=0,
                                mutation_scale=11))


def arriba(c):
    x, y, w, h = c
    return x + w / 2, y + h + 0.25


def abajo(c):
    x, y, w, h = c
    return x + w / 2, y - 0.25


# ---------------------------------------------------------------- recuadros de torre
ax.add_patch(FancyBboxPatch((2, 6), 21, 40, boxstyle="round,pad=0.4,rounding_size=1.5",
                            linewidth=1.0, edgecolor=LECTOR[1], facecolor="none", linestyle=(0, (4, 3))))
ax.text(3.2, 45.7, "Torre del\nlector", ha="left", va="top", fontsize=12, color=LECTOR[1], fontweight="bold", linespacing=1.1)
ax.add_patch(FancyBboxPatch((28, 6), 70, 40, boxstyle="round,pad=0.4,rounding_size=1.5",
                            linewidth=1.0, edgecolor=LIBRO[1], facecolor="none", linestyle=(0, (4, 3))))
ax.text(29.2, 45.7, "Torre del libro", ha="left", va="top", fontsize=12, color=LIBRO[1], fontweight="bold")

# ---------------------------------------------------------------- torre del lector
e_lector = caja(4.5, 8, 16, 5.5, "ID del lector", ENTRADA)
emb_lector = caja(4.5, 21, 16, 6, "Embedding\n(128)", LECTOR)
flecha(*arriba(e_lector), *abajo(emb_lector))

# ---------------------------------------------------------------- torre del libro: entradas
e_texto = caja(30, 8, 20, 5.5, "Resumen (768) +\ngénero one-hot (19)", ENTRADA, tam=10.5)
e_autor = caja(53, 8, 11, 5.5, "Autor", ENTRADA)
e_edit = caja(67, 8, 12, 5.5, "Editorial", ENTRADA)
e_id = caja(82, 8, 14, 5.5, "ID del libro", ENTRADA)

red = caja(30, 17, 20, 7, "Red densa\n128 → 64 → 64", LIBRO, tam=10.5)
emb_autor = caja(53, 17, 11, 7, "Embedding\n(32)", LIBRO, tam=10.5)
emb_edit = caja(67, 17, 12, 7, "Embedding\n(32)", LIBRO, tam=10.5)
emb_id = caja(82, 17, 14, 7, "Embedding\n(64)", LIBRO, tam=10.5)
drop = caja(82, 27, 14, 6, "Dropout de\ncold-start (0,3)", DROP, tam=10)
for a, b in [(e_texto, red), (e_autor, emb_autor), (e_edit, emb_edit), (e_id, emb_id), (emb_id, drop)]:
    flecha(*arriba(a), *abajo(b))

concat = caja(36, 29, 40, 4.5, "Concatenación (192)", LIBRO, tam=10.5)
proy = caja(36, 37, 40, 5, "Proyección lineal + LayerNorm (128)", LIBRO, tam=10.5)
# las tres primeras ramas suben a la concatenación; la del ID entra por el costado
for c in (red, emb_autor, emb_edit):
    x, y = arriba(c)
    flecha(x, y, x, 28.75)
xd, yd, wd, hd = drop
flecha(xd - 0.25, yd + hd / 2, 76.25, 31.25)
flecha(*arriba(concat), *abajo(proy))

# ---------------------------------------------------------------- salida
u = caja(6.5, 50, 12, 5, "u  (128)", LECTOR, tam=11.5)
v = caja(50, 50, 12, 5, "v  (128)", LIBRO, tam=11.5)
flecha(*arriba(emb_lector), *abajo(u))
flecha(*arriba(proy), *abajo(v))
dot = caja(26, 58.5, 30, 5.5, "Afinidad = u · v  (producto punto)", SALIDA_C, tam=11.5, negrita=True)
xu, yu = arriba(u)
xv, yv = arriba(v)
flecha(xu, yu, 33, 58.25)
flecha(xv, yv, 50, 58.25)

fig.tight_layout(pad=0.3)
SALIDA.mkdir(parents=True, exist_ok=True)
fig.savefig(SALIDA / "figura_3_2_two_tower.png", dpi=300, facecolor="white")
fig.savefig(SALIDA / "figura_3_2_two_tower.svg", facecolor="white")
print("ok", SALIDA)
