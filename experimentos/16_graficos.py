"""Genera los SVG de los graficos a partir de los csv de resultados (2026-09-17).

Por que en Python y no escribiendo el SVG a mano: la primera version del grafico
del umbral se escribio con coordenadas calculadas mentalmente y quedaron mal --
un punto caia fuera del area de dibujo. La geometria tiene que derivarse de los
datos, no estimarse. Este script lee los csv y emite el markup.

Convenciones que siguen la guia de visualizacion:
  - El color sigue a la ENTIDAD, no a su posicion: CF siempre azul, Two-Tower
    siempre naranja, Router siempre aqua, Popularidad siempre amarillo, en todos
    los graficos. Paleta validada (banda de luminosidad, piso de croma,
    separacion CVD protan/deutan, vision normal y contraste) en ambos temas.
  - Los dos colores claros quedan bajo 3:1 sobre fondo claro, asi que **todas
    las series van etiquetadas directamente**: la identidad nunca depende solo
    del color.
  - Grilla y ejes: linea fina solida, un tono sobre la superficie. Nunca
    punteada (lee como "proyeccion" cuando es solo grilla).
  - Texto con tokens de texto, nunca con el color de la serie.
  - viewBox con margen para las etiquetas mas externas; todo shape con fill
    explicito (si no, el tema oscuro lo pinta negro sobre negro).

Uso:  python -u experimentos/16_graficos.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "resultados"
SALIDA = Path(__file__).resolve().parents[1] / "resultados" / "graficos.html"
# Copias SUELTAS de cada grafico en informes/figuras/ (2026-09-21): de ahi salen
# los PNG de las figuras de la tesis.
# Un SVG suelto no hereda el CSS de la pagina: lleva los colores del tema claro
# como literales, las reglas de sus clases de texto y un fondo blanco propio (sin
# el fondo, en GitHub con tema oscuro el texto oscuro queda sobre fondo oscuro).
FIGURAS = Path(__file__).resolve().parents[1] / "informes" / "figuras"
TOKENS = {"--surface": "#ffffff", "--ink": "#171c28", "--muted": "#6b7688",
          "--s1": "#2a78d6", "--s2": "#eb6834", "--s3": "#1baf7a", "--s4": "#eda100",
          "--grid": "#e6eaf0", "--gris": "#98a2b3"}
ESTILO_SUELTO = (
    '<style>text{font-family:"IBM Plex Sans",Helvetica,Arial,sans-serif}'
    '.tick{font-family:"IBM Plex Mono",Menlo,Consolas,monospace;font-size:11px;fill:#6b7688}'
    '.axis-title{font-size:11.5px;fill:#6b7688}'
    '.serie{font-size:12.5px;font-weight:600}'
    '.punto{font-size:11.5px;fill:#6b7688}'
    '.punto-alta{font-size:12.5px;font-weight:600;fill:#171c28}</style>')


def svg_suelto(svg: str) -> str:
    """El mismo grafico, autocontenido: se ve igual abierto solo o desde un .md."""
    for var, color in TOKENS.items():
        svg = svg.replace(f"var({var})", color)
    assert "var(--" not in svg, "quedo una variable CSS sin resolver en el SVG suelto"
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    cierre = svg.index(">") + 1
    return (svg[:cierre] + ESTILO_SUELTO
            + '<rect width="100%" height="100%" fill="#ffffff"/>' + svg[cierre:])

# Color por ENTIDAD, no por posicion en la leyenda: CF siempre azul, Two-Tower
# siempre naranja, Router siempre aqua, Popularidad siempre amarillo, en los tres
# graficos. Si un filtro cambia cuantas series hay, las que quedan no cambian de
# color.
#
# Las claves se buscan NORMALIZADAS (sin tildes, minusculas, sin sufijos) porque
# los csv guardan etiquetas ASCII escritas por distintos scripts ("CF clasico",
# "Two-Tower (rank)", "ROUTER"). Depender del texto exacto del csv es fragil:
# basta que un script escriba la etiqueta distinto para que el grafico falle o,
# peor, pinte una serie del color de otra.
SERIE = {
    "cf":          {"var": "--s1", "etq": "ALS"},
    "two-tower":   {"var": "--s2", "etq": "Two-Tower"},
    "router":      {"var": "--s3", "etq": "Híbrido conmutado"},
    "popularidad": {"var": "--s4", "etq": "Popularidad"},
}


def clave(nombre: str) -> str:
    """Normaliza la etiqueta de un csv a la clave canonica de SERIE."""
    n = nombre.strip().lower()
    for a, b in [("á","a"),("é","e"),("í","i"),("ó","o"),("ú","u")]:
        n = n.replace(a, b)
    n = n.replace(" (rank)", "").replace(" (reg)", " reg.").strip()
    # 2026-09-24: en la tesis CF se llama ALS y el router, hibrido conmutado
    return {"cf clasico": "cf", "als": "cf", "hibrido conmutado": "router"}.get(n, n)


def serie(nombre: str):
    """Devuelve la entrada de SERIE, o None si el modelo no es destacado."""
    return SERIE.get(clave(nombre))


def _escala(vals, lo_px, hi_px, lo_v=None, hi_v=None):
    lo_v = min(vals) if lo_v is None else lo_v
    hi_v = max(vals) if hi_v is None else hi_v
    rango = (hi_v - lo_v) or 1.0
    return lambda v: hi_px - (v - lo_v) / rango * (hi_px - lo_px), lo_v, hi_v


def lineas(series, etiquetas_x, titulo_y, w=760, h=330, y_max=None, y_min=0.0,
           fmt="{:.2f}", id_="g", ticks=None, titulo_vertical=None):
    """series: dict nombre -> lista de valores, alineada con etiquetas_x.

    titulo_y va abajo, en el eje horizontal; titulo_vertical, si se pasa, va
    rotado en el eje vertical. ticks fija las marcas del eje vertical (el eje
    va de la primera a la ultima); sin ticks, la grilla divide el rango en
    cuartos."""
    # margenes: mr deja lugar al label directo, segun el nombre mas largo (con
    # "Hibrido conmutado" el margen fijo de 118 lo cortaba)
    largo = max(len(serie(n)["etq"]) for n in series)
    ml, mr, mt, mb = 66, max(118, 20 + 8 * largo), 30, 52
    x0, x1, y0, y1 = ml, w - mr, mt, h - mb
    n = len(etiquetas_x)
    px = [x0 + i * (x1 - x0) / max(n - 1, 1) for i in range(n)]
    todos = [v for vs in series.values() for v in vs]
    if ticks:
        y_min, y_max = ticks[0], ticks[-1]
        assert y_min <= min(todos) and max(todos) <= y_max, "un punto queda fuera del eje"
    y_max = max(todos) * 1.12 if y_max is None else y_max
    sy, lo_v, hi_v = _escala(todos, y0, y1, y_min, y_max)

    o = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart" '
         f'aria-label="{titulo_y}">']
    # grilla horizontal: hairline solida, un tono sobre la superficie
    for v in ticks or [lo_v + f * (hi_v - lo_v) for f in (0, .25, .5, .75, 1)]:
        y = sy(v)
        o.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                 f'stroke="var(--grid)" stroke-width="1" fill="none"/>')
        o.append(f'<text x="{x0-10}" y="{y+3.5:.1f}" text-anchor="end" class="tick">'
                 f'{fmt.format(v)}</text>')
    for i, e in enumerate(etiquetas_x):
        o.append(f'<text x="{px[i]:.1f}" y="{y1+20}" text-anchor="middle" class="tick">{e}</text>')
    o.append(f'<text x="{(x0+x1)/2:.0f}" y="{h-10}" text-anchor="middle" class="axis-title">'
             f'{titulo_y}</text>')
    if titulo_vertical:
        o.append(f'<text x="16" y="{(y0+y1)/2:.0f}" class="axis-title" '
                 f'transform="rotate(-90 16 {(y0+y1)/2:.0f})" text-anchor="middle">'
                 f'{titulo_vertical}</text>')

    etiquetas = []
    for nombre, vs in series.items():
        e = serie(nombre)
        c = f'var({e["var"]})'
        pts = " ".join(f"{px[i]:.1f},{sy(v):.1f}" for i, v in enumerate(vs))
        o.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2" '
                 f'stroke-linejoin="round" stroke-linecap="round"/>')
        for i, v in enumerate(vs):
            o.append(f'<circle cx="{px[i]:.1f}" cy="{sy(v):.1f}" r="4.5" fill="{c}" '
                     f'stroke="var(--surface)" stroke-width="2"/>')
            o.append(f'<circle cx="{px[i]:.1f}" cy="{sy(v):.1f}" r="13" fill="transparent" '
                     f'class="hit" data-s="{e["etq"]}" '
                     f'data-x="{etiquetas_x[i]}" data-v="{v:.4f}"/>')
        etiquetas.append([sy(vs[-1]) + 4, c, e["etq"]])
    # etiqueta directa al final: la identidad no depende solo del color. Si dos
    # series terminan casi en el mismo valor, las etiquetas se separan en vertical
    # para no pisarse (la linea y el punto siguen marcando el valor exacto).
    etiquetas.sort(key=lambda z: z[0])
    for k in range(1, len(etiquetas)):
        etiquetas[k][0] = max(etiquetas[k][0], etiquetas[k - 1][0] + 15)
    for y, c, etq in etiquetas:
        o.append(f'<text x="{x1+11}" y="{y:.1f}" class="serie" fill="{c}">{etq}</text>')
    o.append("</svg>")
    return "\n".join(o)


def dispersion(df, w=760, h=380):
    """hit cálido (x) contra hit frío (y). Se resalta a los modelos que importan
    y el resto queda en gris -- un tono categorico por modelo para contar una
    sola historia es justo el error mas comun."""
    ml, mr, mt, mb = 66, 24, 26, 54
    x0, x1, y0, y1 = ml, w - mr, mt, h - mb
    sx, _, _ = _escala(df.warm, x0, x1, 0, 0.34)
    sx = lambda v: x0 + v / 0.34 * (x1 - x0)
    sy, _, _ = _escala(df.cold, y0, y1, 0, 0.22)

    o = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart" '
         'aria-label="Aciertos en ítems fríos contra ítems con historia">']
    for f in range(5):
        v = f * 0.05
        y = sy(v)
        o.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="var(--grid)" '
                 'stroke-width="1" fill="none"/>')
        o.append(f'<text x="{x0-10}" y="{y+3.5:.1f}" text-anchor="end" class="tick">{v:.2f}</text>')
    for f in range(5):
        v = f * 0.08
        x = sx(v)
        o.append(f'<text x="{x:.1f}" y="{y1+20}" text-anchor="middle" class="tick">{v:.2f}</text>')
    o.append(f'<text x="{(x0+x1)/2:.0f}" y="{h-10}" text-anchor="middle" class="axis-title">'
             'hit@10 en libros con historial  →</text>')
    o.append(f'<text x="16" y="{(y0+y1)/2:.0f}" class="axis-title" '
             f'transform="rotate(-90 16 {(y0+y1)/2:.0f})" text-anchor="middle">'
             'hit@10 en libros sin historial  →</text>')

    # los destacados se dibujan al final: si no, un punto gris casi en el mismo
    # lugar los tapa (EASE caia encima de ALS)
    puntos = {}  # modelo -> (cx, cy, radio, destacado)
    destacado = df.modelo.map(lambda m: serie(m) is not None)
    for _, r in df.assign(_dest=destacado).sort_values("_dest", kind="stable").iterrows():
        dest = serie(r.modelo)
        c = f'var({dest["var"]})' if dest else "var(--gris)"
        rad = 7 if dest else 5
        cx, cy = sx(r.warm), sy(r.cold)
        o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{c}" '
                 f'stroke="var(--surface)" stroke-width="2"/>')
        puntos[r.modelo] = (cx, cy, rad, dest is not None)
    o += etiquetas_dispersion(puntos, y1, w)
    o.append("</svg>")
    return "\n".join(o)


# Lugar de cada etiqueta de la Figura 4.1 (2026-12-09): (lado, fila). En la fila
# 0 la etiqueta va a la altura del punto; desde la 1, arriba del eje, en esa fila,
# unida al punto con una linea vertical. El acomodo automatico anterior encimaba
# las etiquetas de los modelos colaborativos, que caen juntos sobre el eje, y
# dejaba la de EASE al lado del punto de ALS. En cada grupo las filas suben con
# la x, asi ninguna etiqueta cruza la linea de otro punto; si cambian los datos y
# algo se pisa, `etiquetas_dispersion` corta con un error en lugar de dibujarlo.
LUGAR_ETIQUETA = {
    "Aleatorio": ("der", 0), "NMF": ("izq", 0), "PMF": ("der", 0),
    "Two-Tower reg.": ("der", 0), "Content-based": ("izq", 0),
    "Two-Tower": ("izq", 0), "Híbrido conmutado": ("der", 0), "ALS": ("der", 0),
    "SVD": ("izq", 1), "BaselineOnly": ("izq", 2), "Neural CF reg.": ("izq", 3),
    "BPR-MF": ("izq", 1), "Neural CF": ("izq", 2), "Popularidad": ("der", 3),
    "Item-kNN": ("izq", 4),
}
# Puntos que caen uno sobre otro (a menos de 4 px, unos 0,002 de hit@10): comparten la
# etiqueta del punto indicado, que los nombra a los dos ("ALS y EASE")
COMPARTEN = {"User-kNN": "Item-kNN", "EASE": "ALS"}


def etiquetas_dispersion(puntos, y_eje, ancho_svg):
    faltan = set(puntos) - set(LUGAR_ETIQUETA) - set(COMPARTEN)
    assert not faltan, f"modelos sin lugar para la etiqueta: {sorted(faltan)}"
    cajas, guias, o = [], [], []
    for m, (lado, fila) in LUGAR_ETIQUETA.items():
        grupo = [m] + [k for k, v in COMPARTEN.items() if v == m]
        for k in grupo[1:]:
            assert abs(puntos[k][0] - puntos[m][0]) < 4 and abs(puntos[k][1] - puntos[m][1]) < 4, \
                f"{k} ya no cae sobre {m}: necesita su propia etiqueta"
        xs = [puntos[k][0] for k in grupo]
        cx, cy = sum(xs) / len(xs), puntos[m][1]
        rad = max(puntos[k][2] for k in grupo)
        partes = [(k, "punto-alta" if puntos[k][3] else "punto") for k in grupo]
        largo = sum(len(k) * (7.6 if c == "punto-alta" else 7.0) for k, c in partes) + 3 * 7.0 * (len(partes) - 1)
        if fila == 0:
            y = cy + 4
            x = (max(xs) + rad + 5) if lado == "der" else (min(xs) - rad - 5)
        else:
            y = y_eje - 9 - 15 * fila
            x = cx + 4 if lado == "der" else cx - 4
            guias.append((m, cx, y - 4, cy - rad - 1))
            o.append(f'<line x1="{cx:.1f}" y1="{cy - rad - 1:.1f}" x2="{cx:.1f}" y2="{y - 4:.1f}" '
                     'stroke="var(--gris)" stroke-width="1" fill="none"/>')
        a, b = (x, x + largo) if lado == "der" else (x - largo, x)
        cajas.append((m, a, b, y - 10, y + 3))
        clases = {c for _, c in partes}
        if len(clases) == 1:
            cuerpo = " y ".join(k for k, _ in partes)
            clase = clases.pop()
        else:  # "ALS y EASE": el destacado en negrita y el resto en gris
            cuerpo = " y ".join(f'<tspan class="{c}">{k}</tspan>' if c == "punto-alta" else k for k, c in partes)
            clase = "punto"
        # halo del color del fondo: la grilla y el eje no cortan el texto
        o.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{"start" if lado == "der" else "end"}" '
                 f'class="{clase}" stroke="var(--surface)" stroke-width="4" stroke-linejoin="round" '
                 f'paint-order="stroke">{cuerpo}</text>')
    # nada se pisa: etiquetas entre si, etiquetas con puntos y guias con etiquetas
    for i, (m, a, b, s, n) in enumerate(cajas):
        assert 0 <= a and b <= ancho_svg, f"la etiqueta de {m} se sale del grafico"
        for m2, a2, b2, s2, n2 in cajas[i + 1:]:
            assert not (a < b2 and a2 < b and s < n2 and s2 < n), f"se pisan las etiquetas de {m} y {m2}"
        for k, (px, py, rad, _) in puntos.items():
            assert not (a < px + rad and px - rad < b and s < py + rad and py - rad < n), \
                f"la etiqueta de {m} tapa el punto de {k}"
        for m2, gx, g_sup, g_inf in guias:
            assert m2 == m or not (a < gx < b and s < g_inf and g_sup < n), \
                f"la linea de {m2} cruza la etiqueta de {m}"
    return o


def datos(dist, w=760, h=330):
    """Figura 3.1 (2026-11-06). Izquierda: cola larga, la proporcion de libros y
    la de puntuaciones segun cuantas puntuaciones tiene cada libro (los mismos
    tramos que la curva de cruce). Derecha: proporcion de las puntuaciones segun
    su valor, con el tramo de 6 a 10 marcado. Los paneles siguen el orden del
    texto del 3.1. Son datos y no modelos, asi que van en tonos neutros: los
    colores de serie quedan reservados a los modelos."""
    y0, y1 = 30, h - 52
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart" '
         'aria-label="Distribución de las puntuaciones y de las puntuaciones por libro">']

    def eje(x0, x1, tope, ticks, titulo_x, titulo_y, xt):
        sy = lambda v: y1 - v / tope * (y1 - y0)
        for v in ticks:
            o.append(f'<line x1="{x0}" y1="{sy(v):.1f}" x2="{x1}" y2="{sy(v):.1f}" '
                     'stroke="var(--grid)" stroke-width="1" fill="none"/>')
            o.append(f'<text x="{x0-8}" y="{sy(v)+3.5:.1f}" text-anchor="end" class="tick">{v:.0%}</text>')
        o.append(f'<text x="{(x0+x1)/2:.0f}" y="{h-10}" text-anchor="middle" class="axis-title">{titulo_x}</text>')
        o.append(f'<text x="{xt}" y="{(y0+y1)/2:.0f}" class="axis-title" '
                 f'transform="rotate(-90 {xt} {(y0+y1)/2:.0f})" text-anchor="middle">{titulo_y}</text>')
        return sy

    # --- derecha: valor de la puntuacion ---
    p = dist[dist.distribucion == "puntuacion"].assign(v=lambda d: d.grupo.astype(int)).sort_values("v")
    x0, x1 = 452, w - 16
    tope = 0.35
    assert p.puntuaciones.max() <= tope, "una barra queda fuera del eje"
    sy = eje(x0, x1, tope, [0, .1, .2, .3], "puntuación", "% de las puntuaciones", x0 - 46)
    paso = (x1 - x0) / len(p)
    cx = {}
    for i, r in enumerate(p.itertuples()):
        c = x0 + paso * (i + 0.5)
        cx[r.v] = c
        o.append(f'<rect x="{c-9:.1f}" y="{sy(r.puntuaciones):.1f}" width="18" '
                 f'height="{y1-sy(r.puntuaciones):.1f}" fill="var(--muted)"/>')
        o.append(f'<text x="{c:.1f}" y="{y1+18}" text-anchor="middle" class="tick">{r.v}</text>')
    alto = p[p.v >= 6].puntuaciones
    yb = sy(alto.max()) - 12
    a, b = cx[6] - 9, cx[10] + 9
    o.append(f'<polyline points="{a:.1f},{yb+5:.1f} {a:.1f},{yb:.1f} {b:.1f},{yb:.1f} {b:.1f},{yb+5:.1f}" '
             'fill="none" stroke="var(--ink)" stroke-width="1"/>')
    texto = f"{alto.sum():.1%} entre 6 y 10".replace(".", ",")
    o.append(f'<text x="{(a+b)/2:.1f}" y="{yb-6:.1f}" text-anchor="middle" class="punto-alta">{texto}</text>')

    # --- izquierda: cola larga ---
    q = dist[dist.distribucion == "puntuaciones_por_libro"]
    etq = {"1": "1", "2": "2", "3 a 5": "3-5", "6 a 20": "6-20", "21 a 100": "21-100", "Más de 100": "101+"}
    x0, x1 = 62, 362
    tope = 0.5
    assert max(q.libros.max(), q.puntuaciones.max()) <= tope, "una barra queda fuera del eje"
    sy = eje(x0, x1, tope, [0, .1, .2, .3, .4, .5], "puntuaciones de cada libro", "% del total", 16)
    paso = (x1 - x0) / len(q)
    for i, r in enumerate(q.itertuples()):
        c = x0 + paso * (i + 0.5)
        for dx, v, color in ((-9, r.libros, "var(--gris)"), (9, r.puntuaciones, "var(--ink)")):
            o.append(f'<rect x="{c+dx-8:.1f}" y="{sy(v):.1f}" width="16" height="{y1-sy(v):.1f}" fill="{color}"/>')
        o.append(f'<text x="{c:.1f}" y="{y1+18}" text-anchor="middle" class="tick">{etq[r.grupo]}</text>')
        # etiqueta directa sobre la barra mas alta de cada serie
        if r.libros == q.libros.max():
            o.append(f'<text x="{c-17:.1f}" y="{sy(r.libros)-7:.1f}" class="punto">libros</text>')
        if r.puntuaciones == q.puntuaciones.max():
            o.append(f'<text x="{c+17:.1f}" y="{sy(r.puntuaciones)-7:.1f}" text-anchor="end" '
                     'class="punto-alta">puntuaciones</text>')
    o.append("</svg>")
    return "\n".join(o)


def pendientes(d, w=760, h=470):
    """Figura 4.3 (2026-11-06): puesto de cada modelo por NDCG@10 con negativos
    muestreados (izquierda) y en catalogo completo (derecha). Los puestos ocupan
    todas las filas de los dos lados, asi que los numeros funcionan como eje y
    los nombres van por fuera. Se resaltan los modelos de la historia (ALS, el
    Two-Tower y el hibrido con su color de siempre, y BPR-MF, que no tiene
    color asignado, en el tono del texto); el resto queda en gris."""
    xl, xr, mt, mb = 290, 480, 52, 18
    n = len(d)
    sy = lambda pos: mt + (pos - 1) * (h - mt - mb) / (n - 1)
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart" '
         'aria-label="Puesto de cada modelo con negativos muestreados y en catálogo completo">']
    o.append(f'<text x="{xl}" y="{mt-26}" text-anchor="end" class="axis-title">Negativos muestreados</text>')
    o.append(f'<text x="{xr}" y="{mt-26}" text-anchor="start" class="axis-title">Catálogo completo</text>')
    for pos in range(1, n + 1):
        o.append(f'<text x="{xl-12}" y="{sy(pos)+3.5:.1f}" text-anchor="end" class="tick">{pos}</text>')
        o.append(f'<text x="{xr+12}" y="{sy(pos)+3.5:.1f}" text-anchor="start" class="tick">{pos}</text>')

    def estilo(modelo):
        if modelo == "BPR-MF":
            return "var(--ink)"
        s = serie(modelo)
        return f'var({s["var"]})' if s else None

    filas = sorted(d.itertuples(), key=lambda r: estilo(r.modelo) is not None)
    for r in filas:
        c = estilo(r.modelo)
        dest = c is not None
        color = c or "var(--gris)"
        ya, yb = sy(r.pos_s), sy(r.pos_f)
        o.append(f'<line x1="{xl}" y1="{ya:.1f}" x2="{xr}" y2="{yb:.1f}" stroke="{color}" '
                 f'stroke-width="{2.5 if dest else 1.2}" fill="none" stroke-linecap="round"/>')
        for x, y in ((xl, ya), (xr, yb)):
            o.append(f'<circle cx="{x}" cy="{y:.1f}" r="{4.5 if dest else 3}" fill="{color}" '
                     'stroke="var(--surface)" stroke-width="1.5"/>')
        clase, relleno = ("serie", f' fill="{color}"') if dest else ("punto", "")
        o.append(f'<text x="{xl-34}" y="{ya+4:.1f}" text-anchor="end" class="{clase}"{relleno}>{r.modelo}</text>')
        o.append(f'<text x="{xr+34}" y="{yb+4:.1f}" text-anchor="start" class="{clase}"{relleno}>{r.modelo}</text>')
    o.append("</svg>")
    return "\n".join(o)


def main():
    salida = {}

    # --- 1. trade-off frio / calido ---
    a = pd.read_csv(RES / "metricas_completas_sampleado.csv")
    d = pd.DataFrame({
        "modelo": a.modelo.str.replace(" (rank)", "", regex=False).str.replace(" (reg)", " reg.", regex=False),
        "cold": a["hitrate@10_cold"], "warm": a["hitrate@10_warm"]})
    d["modelo"] = d.modelo.replace({"CF clasico": "ALS", "ROUTER": "Híbrido conmutado"})
    # el lugar de cada etiqueta esta en LUGAR_ETIQUETA (2026-12-09)
    salida["dispersion"] = dispersion(d)
    print("1. dispersión frío/cálido — %d modelos" % len(d))

    # --- 2. curva de cruce ---
    f = RES / "curva_de_cruce.csv"
    if f.exists():
        c = pd.read_csv(f)
        orden = ["0", "1", "2", "3-5", "6-20", "21-100", "101+"]
        t = c.groupby(["modelo", "segmento"])["hit@10"].mean().unstack()[orden]
        # 2026-11-05: marcas redondas en el eje vertical (con cuartos del rango
        # salian 0.19, 0.38...) y "hit@10" como titulo de ese eje
        salida["cruce"] = lineas(
            {m: list(t.loc[m]) for m in t.index if serie(m)},
            orden, "interacciones del libro en entrenamiento", id_="cruce",
            ticks=[0, .2, .4, .6, .8], fmt="{:.1f}", titulo_vertical="hit@10")
        print("2. curva de cruce — %s" % orden)
    else:
        print("2. curva de cruce — PENDIENTE (falta curva_de_cruce.csv)")

    # --- 3. cold-start de lector ---
    s = pd.read_csv(RES / "cold_start_lector.csv")
    salida["lector"] = lineas(
        {c: list(s[c]) for c in s.columns if serie(c)},
        list(s.segmento), "interacciones del lector en entrenamiento", y_max=0.72, id_="lector")
    print("3. cold-start de lector — %s" % list(s.segmento))

    # --- 4. umbral del router (validacion) ---
    f = RES / "umbral_router.csv"
    if f.exists():
        u = pd.read_csv(f)
        # 2026-11-08: el barrido es umbral x peso de ALS (experimento 11); la
        # curva es la del peso de la config final (las referencias no tienen peso)
        if "peso_als" in u.columns:
            from src.config_final import CONFIG_FINAL
            cfg = CONFIG_FINAL["router"]
            peso = cfg.get("peso_cf", 0.5) if cfg.get("modo") == "mixto" else 1.0
            u = u[u["peso_als"].isna() | (u["peso_als"] == peso)]
        m = u.groupby("umbral", sort=False)["ndcg@10"].mean()
        nums = [k for k in m.index if str(k).isdigit()]
        salida["umbral"] = lineas(
            {"Híbrido conmutado": [m[k] for k in nums],
             "ALS": [m["CF solo"]] * len(nums),
             "Two-Tower": [m["Two-Tower solo"]] * len(nums)},
            [str(k) for k in nums], "umbral: interacciones del libro en entrenamiento",
            y_min=0.39, y_max=0.44, fmt="{:.3f}", id_="umbral")
        print("4. umbral del router — %s" % nums)

    # --- 5. distribuciones del dataset (Figura 3.1, 2026-11-06) ---
    f = RES / "distribuciones_dataset.csv"
    if f.exists():
        salida["datos"] = datos(pd.read_csv(f))
        print("5. distribuciones del dataset")
    else:
        print("5. distribuciones del dataset — PENDIENTE (correr experimentos/27_estadisticas_dataset.py)")

    # --- 6. puesto de cada modelo en los dos protocolos (Figura 4.3, 2026-11-06) ---
    # mismas fuentes y mismo criterio de puesto que la Tabla 4.12
    # (experimentos/32_tablas_capitulo_4.py); nombres como en la Figura 4.1
    nombres = {"CF clasico": "ALS", "ROUTER": "Híbrido conmutado",
               "Two-Tower (rank)": "Two-Tower", "Two-Tower (ranking)": "Two-Tower",
               "Two-Tower (reg)": "Two-Tower reg.", "Two-Tower (regresion)": "Two-Tower reg.",
               "Neural CF (rank)": "Neural CF", "Neural CF (ranking)": "Neural CF",
               "Neural CF (reg)": "Neural CF reg.", "Neural CF (regresion)": "Neural CF reg.",
               "Content-based (resumen)": "Content-based"}
    full = pd.read_csv(RES / "metricas_completas_full.csv")
    mae = pd.read_csv(RES / "tabla_maestra.csv")
    s = mae.assign(modelo=mae.modelo.replace(nombres)).set_index("modelo")["ndcg@10"]
    c = full.assign(modelo=full.modelo.replace(nombres)).set_index("modelo")["ndcg@10_full"]
    assert set(s.index) == set(c.index), "los dos protocolos no tienen los mismos modelos"
    puestos = pd.DataFrame({"pos_s": s.rank(ascending=False, method="min"),
                            "pos_f": c.rank(ascending=False, method="min")}).astype(int)
    salida["protocolos"] = pendientes(puestos.rename_axis("modelo").reset_index())
    print("6. puestos en los dos protocolos — %d modelos" % len(puestos))

    SALIDA.write_text("\n\n<!-- ===== -->\n\n".join(
        f"<!-- {k} -->\n{v}" for k, v in salida.items()), encoding="utf-8")
    print("\nGuardado en %s" % SALIDA)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    for k, v in salida.items():
        (FIGURAS / f"{k}.svg").write_text(svg_suelto(v), encoding="utf-8")
    print("SVG sueltos en %s: %s" % (FIGURAS, ", ".join(f"{k}.svg" for k in salida)))


if __name__ == "__main__":
    main()
