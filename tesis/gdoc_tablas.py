"""Estilo de tabla academico (sin color, reglas horizontales) para las tablas del
Google Doc de la tesis (2026-10-13).

Uso:  python tesis/gdoc_tablas.py LECTURA.json SALIDA.json
      LECTURA = resultado guardado de read_doc; SALIDA = requests + writeControl
      para update_doc. Solo estilos: no mueve indices.
"""
import json
import re
import sys

LECTURA = sys.argv[1]
SALIDA = sys.argv[2]
d = json.load(open(LECTURA, encoding="utf-8"))["content"]
body = d["tabs"][0]["documentTab"]["body"]["content"]
NEGRO = {"color": {"rgbColor": {}}}
NUM = re.compile(r"^[+\-−]?\d[\d.,]*%?( \(\d+\))?$")


def borde(pt):
    return {"color": NEGRO, "width": {"magnitude": pt, "unit": "PT"}, "dashStyle": "SOLID"}


def texto_celda(cell):
    return "".join(x.get("textRun", {}).get("content", "")
                   for par in cell["content"] for x in par.get("paragraph", {}).get("elements", [])).strip()


req = []
for e in body:
    if "table" not in e:
        continue
    S = e["startIndex"]
    t = e["table"]
    R, C = t["rows"], t["columns"]
    filas = t["tableRows"]
    # celdas combinadas: (fila, col) cabeza -> rowSpan; celdas cubiertas -> fila cabeza
    span, cubierta = {}, {}
    for r, row in enumerate(filas):
        for c, cell in enumerate(row["tableCells"]):
            rs = cell.get("tableCellStyle", {}).get("rowSpan", 1)
            if rs > 1:
                span[(r, c)] = rs
                for k in range(1, rs):
                    cubierta[(r + k, c)] = r

    def rango(r, c, rs=1, cs=1):
        return {"tableCellLocation": {"tableStartLocation": {"index": S}, "rowIndex": r, "columnIndex": c},
                "rowSpan": rs, "columnSpan": cs}

    def rangos_fila(r, hacia_abajo=False):
        """Rangos que cubren la fila r sin cortar celdas combinadas. Con
        hacia_abajo, una celda cubierta por una combinacion de arriba se
        representa por la celda combinada entera (para el borde inferior)."""
        out, sueltas = [], []
        for c in range(C):
            if (r, c) in span:
                out.append(rango(r, c, span[(r, c)]))
            elif (r, c) in cubierta:
                if hacia_abajo:
                    h = cubierta[(r, c)]
                    out.append(rango(h, c, span[(h, c)]))
            else:
                sueltas.append(c)
        # columnas sueltas contiguas en un solo rango
        bloque = []
        for c in sueltas + [None]:
            if bloque and (c is None or c != bloque[-1] + 1):
                out.append(rango(r, bloque[0], 1, len(bloque)))
                bloque = []
            if c is not None:
                bloque.append(c)
        return out

    def estilo(rangos, campos):
        for rg in rangos:
            req.append({"updateTableCellStyle": {"tableRange": rg, "tableCellStyle": campos, "fields": ",".join(campos)}})

    # 1. toda la tabla: sin fondo, sin bordes, contenido arriba
    sin = borde(0)
    req.append({"updateTableCellStyle": {"tableStartLocation": {"index": S}, "tableCellStyle": {
        "backgroundColor": {}, "borderTop": sin, "borderBottom": sin, "borderLeft": sin, "borderRight": sin,
        "contentAlignment": "TOP"}, "fields": "backgroundColor,borderTop,borderBottom,borderLeft,borderRight,contentAlignment"}})
    # 2. reglas: arriba del encabezado (gruesa) y debajo (fina)
    estilo([rango(0, 0, 1, C)], {"borderTop": borde(1.25), "borderBottom": borde(0.6)})
    estilo(rangos_fila(1), {"borderTop": borde(0.6)})
    # 3. regla fina entre grupos: filas (desde la 2) donde empieza una celda combinada en la columna 0
    for r in range(2, R):
        if (r, 0) in span or ((r, 0) not in cubierta and any((rr, 0) in span for rr in range(1, r))):
            # empieza un grupo nuevo si la columna 0 no esta cubierta por una combinacion de arriba
            # y la tabla tiene grupos (alguna combinacion en la columna 0)
            estilo(rangos_fila(r), {"borderTop": borde(0.6)})
            estilo(rangos_fila(r - 1, hacia_abajo=True), {"borderBottom": borde(0.6)})
    # una fila de promedio o total se separa con una regla fina
    if texto_celda(filas[R - 1]["tableCells"][0]).replace("*", "") in ("Promedio", "Total"):
        estilo(rangos_fila(R - 1), {"borderTop": borde(0.6)})
        estilo(rangos_fila(R - 2, hacia_abajo=True), {"borderBottom": borde(0.6)})
    # 4. regla gruesa al final
    estilo(rangos_fila(R - 1, hacia_abajo=True), {"borderBottom": borde(1.25)})
    # 5. texto del encabezado en negro (venia blanco sobre azul), alineado a la izquierda
    h0, h1 = filas[0]["tableCells"][0], filas[0]["tableCells"][-1]
    req.append({"updateTextStyle": {"range": {"startIndex": h0["startIndex"] + 1, "endIndex": h1["endIndex"]},
                                    "textStyle": {"foregroundColor": NEGRO}, "fields": "foregroundColor"}})
    req.append({"updateParagraphStyle": {"range": {"startIndex": h0["startIndex"] + 1, "endIndex": h1["endIndex"]},
                                         "paragraphStyle": {"alignment": "START"}, "fields": "alignment"}})
    # 6. columnas numericas a la derecha (encabezado incluido), por bloques contiguos de cada fila
    numericas = [c for c in range(C)
                 if all(NUM.match(texto_celda(filas[r]["tableCells"][c]).replace("*", ""))
                        for r in range(1, R) if (r, c) not in cubierta and texto_celda(filas[r]["tableCells"][c]))]
    if numericas:
        for r in range(R):
            celdas = filas[r]["tableCells"]
            bloque = []
            for c in numericas + [None]:
                if bloque and (c is None or c != bloque[-1] + 1):
                    a, b = celdas[bloque[0]], celdas[bloque[-1]]
                    req.append({"updateParagraphStyle": {"range": {"startIndex": a["startIndex"] + 1, "endIndex": b["endIndex"]},
                                                         "paragraphStyle": {"alignment": "END"}, "fields": "alignment"}})
                    bloque = []
                if c is not None:
                    bloque.append(c)
    print(f"tabla en {S}: {R}x{C}, combinadas {len(span)}, numericas {numericas}")

out = {"requests": req, "writeControl": {"requiredRevisionId": d["revisionId"]}}
json.dump(out, open(SALIDA, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("requests:", len(req), "| bytes:", len(json.dumps(out, ensure_ascii=False, separators=(",", ":"))))
