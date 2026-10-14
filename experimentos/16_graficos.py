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
# Copias SUELTAS de cada grafico para informes/tablas_y_graficos.md (2026-09-21).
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
           fmt="{:.2f}", id_="g"):
    """series: dict nombre -> lista de valores, alineada con etiquetas_x."""
    # margenes: mr deja lugar al label directo, segun el nombre mas largo (con
    # "Hibrido conmutado" el margen fijo de 118 lo cortaba)
    largo = max(len(serie(n)["etq"]) for n in series)
    ml, mr, mt, mb = 66, max(118, 20 + 8 * largo), 30, 52
    x0, x1, y0, y1 = ml, w - mr, mt, h - mb
    n = len(etiquetas_x)
    px = [x0 + i * (x1 - x0) / max(n - 1, 1) for i in range(n)]
    todos = [v for vs in series.values() for v in vs]
    y_max = max(todos) * 1.12 if y_max is None else y_max
    sy, lo_v, hi_v = _escala(todos, y0, y1, y_min, y_max)

    o = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart" '
         f'aria-label="{titulo_y}">']
    # grilla horizontal: hairline solida, un tono sobre la superficie
    for f in (0, .25, .5, .75, 1):
        v = lo_v + f * (hi_v - lo_v)
        y = sy(v)
        o.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                 f'stroke="var(--grid)" stroke-width="1" fill="none"/>')
        o.append(f'<text x="{x0-10}" y="{y+3.5:.1f}" text-anchor="end" class="tick">'
                 f'{fmt.format(v)}</text>')
    for i, e in enumerate(etiquetas_x):
        o.append(f'<text x="{px[i]:.1f}" y="{y1+20}" text-anchor="middle" class="tick">{e}</text>')
    o.append(f'<text x="{(x0+x1)/2:.0f}" y="{h-10}" text-anchor="middle" class="axis-title">'
             f'{titulo_y}</text>')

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

    etiquetas = []
    # los destacados se dibujan al final: si no, un punto gris casi en el mismo
    # lugar los tapa (EASE caia encima de ALS)
    destacado = df.modelo.map(lambda m: serie(m) is not None)
    for _, r in df.assign(_dest=destacado).sort_values("_dest", kind="stable").iterrows():
        dest = serie(r.modelo)
        c = f'var({dest["var"]})' if dest else "var(--gris)"
        rad = 7 if dest else 5
        cx, cy = sx(r.warm), sy(r.cold)
        o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{c}" '
                 f'stroke="var(--surface)" stroke-width="2"/>')
        anchor, dx = ("end", -12) if r.get("izq", False) else ("start", 12)
        etiquetas.append({"x": cx + dx, "y": cy + 4, "cx": cx, "cy": cy, "anchor": anchor,
                          "clase": "punto-alta" if dest else "punto", "texto": r.modelo,
                          "prioridad": 1 if dest else 0})
    # Etiquetas sin pisarse: los modelos colaborativos tienen hit frio ~0 y caen
    # casi en el mismo lugar. Los destacados conservan su posicion; una etiqueta
    # que choca con otra ya ubicada se sube de a 15 px y se une a su punto con una
    # linea fina, asi se sigue leyendo a que punto pertenece.
    # los puntos tambien son obstaculos: una etiqueta no puede taparle el
    # marcador a otro modelo (con 16 modelos, los colaborativos caen juntos)
    ubicadas = [(e["cx"] - 9, e["cx"] + 9, e["cy"] + 4) for e in etiquetas]
    for et in sorted(etiquetas, key=lambda e: (-e["prioridad"], e["cx"])):
        ancho = 7.0 * len(et["texto"])
        a, b = (et["x"] - ancho, et["x"]) if et["anchor"] == "end" else (et["x"], et["x"] + ancho)
        y = et["y"]
        propio = (et["cx"] - 9, et["cx"] + 9, et["cy"] + 4)
        while any(a < b2 and a2 < b and abs(y - y2) < 14
                  for a2, b2, y2 in ubicadas if (a2, b2, y2) != propio):
            y -= 15
        ubicadas.append((a, b, y))
        if abs(y - et["y"]) > 1:
            o.append(f'<line x1="{et["cx"]:.1f}" y1="{et["cy"]:.1f}" x2="{et["x"]:.1f}" '
                     f'y2="{y - 4:.1f}" stroke="var(--gris)" stroke-width="1" fill="none"/>')
        o.append(f'<text x="{et["x"]:.1f}" y="{y:.1f}" text-anchor="{et["anchor"]}" '
                 f'class="{et["clase"]}">{et["texto"]}</text>')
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
    d["izq"] = d.modelo.isin(["ALS", "Item-kNN", "Neural CF", "Híbrido conmutado"])
    salida["dispersion"] = dispersion(d)
    print("1. dispersión frío/cálido — %d modelos" % len(d))

    # --- 2. curva de cruce ---
    f = RES / "curva_de_cruce.csv"
    if f.exists():
        c = pd.read_csv(f)
        orden = ["0", "1", "2", "3-5", "6-20", "21-100", "101+"]
        t = c.groupby(["modelo", "segmento"])["hit@10"].mean().unstack()[orden]
        salida["cruce"] = lineas(
            {m: list(t.loc[m]) for m in t.index if serie(m)},
            orden, "interacciones del libro en entrenamiento", id_="cruce")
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
        m = u.groupby("umbral", sort=False)["ndcg@10"].mean()
        nums = [k for k in m.index if str(k).isdigit()]
        salida["umbral"] = lineas(
            {"Híbrido conmutado": [m[k] for k in nums],
             "ALS": [m["CF solo"]] * len(nums),
             "Two-Tower": [m["Two-Tower solo"]] * len(nums)},
            [str(k) for k in nums], "umbral: interacciones del libro en entrenamiento",
            y_min=0.39, y_max=0.44, fmt="{:.3f}", id_="umbral")
        print("4. umbral del router — %s" % nums)

    SALIDA.write_text("\n\n<!-- ===== -->\n\n".join(
        f"<!-- {k} -->\n{v}" for k, v in salida.items()), encoding="utf-8")
    print("\nGuardado en %s" % SALIDA)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    for k, v in salida.items():
        (FIGURAS / f"{k}.svg").write_text(svg_suelto(v), encoding="utf-8")
    print("SVG sueltos en %s: %s" % (FIGURAS, ", ".join(f"{k}.svg" for k in salida)))


if __name__ == "__main__":
    main()
