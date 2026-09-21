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
    "cf":          {"var": "--s1", "etq": "CF clásico"},
    "two-tower":   {"var": "--s2", "etq": "Two-Tower"},
    "router":      {"var": "--s3", "etq": "Router"},
    "popularidad": {"var": "--s4", "etq": "Popularidad"},
}


def clave(nombre: str) -> str:
    """Normaliza la etiqueta de un csv a la clave canonica de SERIE."""
    n = nombre.strip().lower()
    for a, b in [("á","a"),("é","e"),("í","i"),("ó","o"),("ú","u")]:
        n = n.replace(a, b)
    n = n.replace(" (rank)", "").replace(" (reg)", " reg.").strip()
    return {"cf clasico": "cf"}.get(n, n)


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
    ml, mr, mt, mb = 66, 118, 30, 52        # margenes: mr deja lugar al label directo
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
        # etiqueta directa al final: la identidad no depende solo del color
        o.append(f'<text x="{x1+11}" y="{sy(vs[-1])+4:.1f}" class="serie" fill="{c}">'
                 f'{e["etq"]}</text>')
    o.append("</svg>")
    return "\n".join(o)


def dispersion(df, w=760, h=380):
    """hit cálido (x) contra hit frío (y). Nueve modelos: se resalta a los tres
    que importan y el resto queda en gris -- ocho tonos categoricos para contar
    una sola historia es justo el error mas comun."""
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
             'hit@10 en ítems CON historia  →</text>')
    o.append(f'<text x="16" y="{(y0+y1)/2:.0f}" class="axis-title" '
             f'transform="rotate(-90 16 {(y0+y1)/2:.0f})" text-anchor="middle">'
             'hit@10 en ítems NUEVOS  →</text>')

    for _, r in df.iterrows():
        dest = serie(r.modelo)
        c = f'var({dest["var"]})' if dest else "var(--gris)"
        rad = 7 if dest else 5
        o.append(f'<circle cx="{sx(r.warm):.1f}" cy="{sy(r.cold):.1f}" r="{rad}" fill="{c}" '
                 f'stroke="var(--surface)" stroke-width="2"/>')
        anchor, dx = ("end", -12) if r.get("izq", False) else ("start", 12)
        clase = "punto-alta" if dest else "punto"
        o.append(f'<text x="{sx(r.warm)+dx:.1f}" y="{sy(r.cold)+4:.1f}" text-anchor="{anchor}" '
                 f'class="{clase}">{r.modelo}</text>')
    o.append("</svg>")
    return "\n".join(o)


def main():
    salida = {}

    # --- 1. trade-off frio / calido ---
    a = pd.read_csv(RES / "metricas_completas_sampleado.csv")
    d = pd.DataFrame({
        "modelo": a.modelo.str.replace(" (rank)", "", regex=False).str.replace(" (reg)", " reg.", regex=False),
        "cold": a["hitrate@10_cold"], "warm": a["hitrate@10_warm"]})
    d["modelo"] = d.modelo.replace({"CF clasico": "CF clásico", "ROUTER": "Router"})
    d["izq"] = d.modelo.isin(["CF clásico", "Item-kNN", "Neural CF", "Router"])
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

    SALIDA.write_text("\n\n<!-- ===== -->\n\n".join(
        f"<!-- {k} -->\n{v}" for k, v in salida.items()), encoding="utf-8")
    print("\nGuardado en %s" % SALIDA)


if __name__ == "__main__":
    main()
