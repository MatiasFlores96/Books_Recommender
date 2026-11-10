"""Inserta en el Google Doc de la tesis un tramo nuevo del borrador (2026-10-14).

Lleva al Doc las secciones de tesis/borrador.md que van desde un titulo
"## N.N." hasta otro (o hasta el capitulo siguiente), con el formato del resto
del documento. Cada lote de la API se arma con los indices de una lectura
posterior a la escritura anterior, por eso el trabajo va en fases:

  texto    inserta el texto antes del titulo del capitulo siguiente del Doc (por
           defecto "Capítulo 5"). Cada tabla queda como un renglon ⟦Tabla N.M⟧
           y cada figura como "[Imagen: archivo]" seguido de su epigrafe.
  estilos  titulos de seccion, cursivas y negritas del texto, renglon de la
           figura y su epigrafe.
  tablas   reemplaza cada marcador por su tabla, con el epigrafe abajo y el
           parrafo minimo de 4 pt que Google deja antes de cada tabla. Va de la
           ultima tabla a la primera; si no entran todas en un lote, la
           siguiente corrida (con una lectura nueva) toma las que quedan.
  formato  estilo academico de las tablas nuevas (el mismo de gdoc_tablas.py:
           sin color, regla gruesa arriba y abajo, fina bajo el encabezado y
           entre grupos), anchos de columna, cuerpo de 10 pt, columnas
           numericas a la derecha, negritas y cursivas de las celdas. Los
           grupos se marcan con la primera celda vacia, sin combinar celdas.

Las fases de solo estilos (estilos, formato) no mueven indices: si el lote no
entra en --max-bytes, se parte en tramos y --parte K elige cual escribir (cada
tramo se manda con el revisionId de una lectura nueva).

Uso:  python tesis/gdoc_insertar.py FASE LECTURA.json SALIDA.json
          [--desde "## 4.4."] [--hasta "## 4.7."] [--antes "Capítulo 5" | --al-final | --al-inicio]
          [--max-bytes 24000] [--parte 1]
"""

import argparse
import json
import re
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from armar_html import anchos  # noqa: E402

BORRADOR = AQUI / "borrador.md"
NEGRO = {"color": {"rgbColor": {}}}
GRIS = {"color": {"rgbColor": {"red": 0.34901962, "green": 0.34901962, "blue": 0.34901962}}}
NUM = re.compile(r"^([+\-−]?\d[\d.,]*%?( \(\d+\))?|\d+ de \d+)$")
PT = lambda v: {"magnitude": v, "unit": "PT"}  # noqa: E731


# ------------------------------------------------------------------ borrador
def en_linea(md):
    """Markdown en linea -> (texto plano, [(ini, fin, 'bold'|'italic')]) en unidades UTF-16."""
    texto, marcas = "", []
    for m in re.finditer(r"\*\*(.+?)\*\*|\*(.+?)\*|([^*]+)", md):
        if m.group(1) is not None:
            interno, sub = en_linea(m.group(1))
            marcas.append((len(texto), len(texto) + len(interno), "bold"))
            marcas += [(len(texto) + a, len(texto) + b, k) for a, b, k in sub]
            texto += interno
        elif m.group(2) is not None:
            marcas.append((len(texto), len(texto) + len(m.group(2)), "italic"))
            texto += m.group(2)
        else:
            texto += m.group(3)
    assert all(ord(c) < 0x10000 for c in texto), "caracter fuera del BMP: el largo UTF-16 no es len()"
    return texto, marcas


def bloques(desde, hasta):
    """Bloques del borrador entre `desde` y `hasta` (o el siguiente '# ')."""
    lineas = BORRADOR.read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lineas) if l.startswith(desde))
    out, parrafo = [], []

    def volcar():
        if parrafo:
            out.append({"tipo": "p", "md": " ".join(parrafo)})
            parrafo.clear()

    while i < len(lineas):
        l = lineas[i].rstrip()
        if (hasta and l.startswith(hasta)) or (l.startswith("# ") and out):
            break
        if not l.strip() or l.startswith("::nota"):
            volcar()
        elif l.startswith("# ") and not out:
            out.append({"tipo": "h1", "md": l[2:]})
        elif l.startswith("## "):
            volcar()
            out.append({"tipo": "h2", "md": l[3:]})
        elif l.startswith("::tabla "):
            volcar()
            filas = []
            while i + 1 < len(lineas) and lineas[i + 1].strip().startswith("|"):
                i += 1
                filas.append([c.strip() for c in lineas[i].strip().strip("|").split("|")])
            num = re.match(r"(Tabla [\dA-Z]+\.\d+)\.", l[8:]).group(1)
            out.append({"tipo": "tabla", "num": num, "md": l[8:], "filas": [filas[0]] + filas[2:]})
        elif l.startswith("::figura "):
            volcar()
            ruta, cap = [x.strip() for x in l[9:].split("|", 1)]
            out.append({"tipo": "fig", "md": f"[Imagen: {Path(ruta).name}]"})
            out.append({"tipo": "fcap", "md": cap})
        elif l.startswith("- "):
            raise SystemExit("las listas no estan soportadas en esta fase")
        else:
            parrafo.append(l.strip())
        i += 1
    volcar()
    for b in out:
        b["texto"], b["marcas"] = en_linea(b["md"])
        if b["tipo"] == "tabla":
            b["texto"] = f"⟦{b['num']}⟧"
    return out


# ------------------------------------------------------------------ lectura
def leer(ruta):
    d = json.load(open(ruta, encoding="utf-8"))
    d = d.get("content", d)
    return d, d["tabs"][0]["documentTab"]["body"]["content"]


def texto_par(e):
    return "".join(r.get("textRun", {}).get("content", "") for r in e["paragraph"].get("elements", []))


def texto_celda(cell):
    return "".join(texto_par(p) for p in cell["content"] if "paragraph" in p).rstrip("\n")


def salida(args, req, revision, partir=True):
    """Escribe el lote. Con partir, si no entra en max-bytes lo parte en tramos y escribe
    el pedido con --parte (solo para fases que no mueven indices)."""
    tramos, actual = [], []
    for r in req:
        if partir and actual and len(json.dumps(actual + [r], ensure_ascii=False, separators=(",", ":"))) > args.max_bytes:
            tramos.append(actual)
            actual = []
        actual.append(r)
    if actual:
        tramos.append(actual)
    elegido = tramos[args.parte - 1] if tramos else []
    out = {"requests": elegido, "writeControl": {"requiredRevisionId": revision}}
    Path(args.salida).write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"tramo {args.parte} de {len(tramos)} | requests {len(elegido)} | bytes "
          f"{len(json.dumps(out, ensure_ascii=False, separators=(',', ':')))}")


# ------------------------------------------------------------------ fases
def fase_texto(args, d, body, bl):
    primero = bl[0]["texto"]
    assert not any("paragraph" in e and texto_par(e).startswith(primero) for e in body), "el tramo ya esta en el Doc"
    if args.al_inicio:
        # preliminares (resumen): antes del primer parrafo del Doc, el titulo del Cap. 1
        primero_doc = next(e for e in body if "paragraph" in e)
        pos = primero_doc["startIndex"]
        texto = "\n".join(b["texto"] for b in bl) + "\n"
        req = [{"insertText": {"location": {"index": pos}, "text": texto}},
               {"updateTextStyle": {"range": {"startIndex": pos, "endIndex": pos + len(texto)},
                                    "textStyle": {}, "fields": "bold,italic"}}]
        print(f"insercion en {pos}, antes de: {texto_par(primero_doc)[:60]!r} | {len(bl)} parrafos")
        salida(args, req, d["revisionId"], partir=False)
        return
    if args.al_final:
        # los anexos van al final del Doc, despues de su titulo "Apendices o Anexos"
        previo = body[-1]
    else:
        k = next(k for k, e in enumerate(body) if "paragraph" in e
                 and e["paragraph"]["paragraphStyle"].get("namedStyleType") == "HEADING_1"
                 and texto_par(e).startswith(args.antes))
        previo = body[k - 1]
    # el parrafo previo es el ultimo del capitulo anterior o, si el capitulo esta vacio, su titulo:
    # en ese caso los parrafos nuevos heredan el estilo del titulo y la fase "estilos" los corrige
    assert "paragraph" in previo and previo["paragraph"]["paragraphStyle"].get("namedStyleType") in (
        "NORMAL_TEXT", "HEADING_1")
    pos = previo["endIndex"] - 1
    texto = "\n" + "\n".join(b["texto"] for b in bl)
    req = [{"insertText": {"location": {"index": pos}, "text": texto}},
           {"updateTextStyle": {"range": {"startIndex": pos, "endIndex": pos + len(texto)},
                                "textStyle": {}, "fields": "bold,italic"}}]
    print(f"insercion en {pos}, despues de: {texto_par(previo)[:60]!r} | {len(bl)} parrafos, {len(texto)} caracteres")
    salida(args, req, d["revisionId"], partir=False)


def ubicar(body, bl):
    """Empareja cada bloque con su elemento del Doc, en orden, desde el primer titulo."""
    k = next(k for k, e in enumerate(body) if "paragraph" in e and texto_par(e) == bl[0]["texto"] + "\n")
    pares = []
    for b in bl:
        e = body[k]
        if b["tipo"] == "tabla" and "paragraph" in e and texto_par(e) == "\n" and "table" in body[k + 1]:
            pares.append((b, body[k + 1]))  # ya reemplazado: espaciador + tabla + epigrafe
            k += 3
            continue
        assert "paragraph" in e and texto_par(e) == b["texto"] + "\n", (b["texto"][:50], texto_par(e)[:50])
        pares.append((b, e))
        k += 1
    return pares


def fase_estilos(args, d, body, bl):
    req = []
    for b, e in ubicar(body, bl):
        s, f = e["startIndex"], e["endIndex"]
        if b["tipo"] == "h1":
            # el primer titulo del Doc (resumen, --al-inicio) no lleva salto de pagina; los demas
            # preliminares (abstract), si
            req.append({"updateParagraphStyle": {"range": {"startIndex": s, "endIndex": f}, "paragraphStyle": {
                "namedStyleType": "HEADING_1", "keepWithNext": True, "pageBreakBefore": not args.al_inicio},
                "fields": "namedStyleType,keepWithNext,pageBreakBefore,alignment,indentFirstLine,lineSpacing,"
                          "spaceAbove,spaceBelow"}})
        elif b["tipo"] == "h2":
            req.append({"updateParagraphStyle": {"range": {"startIndex": s, "endIndex": f}, "paragraphStyle": {
                "namedStyleType": "HEADING_2", "keepWithNext": True, "spaceAbove": PT(0)},
                "fields": "namedStyleType,keepWithNext,spaceAbove,alignment,indentFirstLine,lineSpacing,spaceBelow,"
                          "pageBreakBefore"}})
        elif b["tipo"] == "p":
            # estilo del cuerpo explicito (el mismo de los parrafos del Doc), por si el parrafo
            # heredo el estilo de un titulo
            req.append({"updateParagraphStyle": {"range": {"startIndex": s, "endIndex": f}, "paragraphStyle": {
                "namedStyleType": "NORMAL_TEXT", "alignment": "JUSTIFIED", "indentFirstLine": PT(25.511810347789854),
                "lineSpacing": 115, "spaceBelow": PT(6)},
                "fields": "namedStyleType,alignment,indentFirstLine,lineSpacing,spaceBelow,spaceAbove,keepWithNext,"
                          "keepLinesTogether,pageBreakBefore"}})
        elif b["tipo"] == "tabla" and "paragraph" in e:
            # marcador todavia sin reemplazar: estilo de cuerpo, porque si heredo el de un titulo (anexos,
            # capitulo vacio) el espaciador y el epigrafe de la tabla heredarian su salto de pagina
            req.append({"updateParagraphStyle": {"range": {"startIndex": s, "endIndex": f}, "paragraphStyle": {
                "namedStyleType": "NORMAL_TEXT", "alignment": "JUSTIFIED", "lineSpacing": 115},
                "fields": "namedStyleType,alignment,indentFirstLine,lineSpacing,spaceBelow,spaceAbove,keepWithNext,"
                          "keepLinesTogether,pageBreakBefore"}})
        elif b["tipo"] == "fig":
            req.append({"updateParagraphStyle": {"range": {"startIndex": s, "endIndex": f}, "paragraphStyle": {
                "namedStyleType": "NORMAL_TEXT", "alignment": "CENTER", "keepLinesTogether": True,
                "keepWithNext": True, "spaceBelow": PT(2)},
                "fields": "namedStyleType,alignment,keepLinesTogether,keepWithNext,spaceBelow,spaceAbove,indentFirstLine,lineSpacing"}})
            req.append({"updateTextStyle": {"range": {"startIndex": s, "endIndex": f}, "textStyle": {
                "fontSize": PT(10), "foregroundColor": GRIS}, "fields": "fontSize,foregroundColor"}})
        elif b["tipo"] == "fcap":
            req.append({"updateParagraphStyle": {"range": {"startIndex": s, "endIndex": f}, "paragraphStyle": {
                "namedStyleType": "NORMAL_TEXT", "alignment": "CENTER", "spaceBelow": PT(12)},
                "fields": "namedStyleType,alignment,spaceBelow,spaceAbove,indentFirstLine,lineSpacing,keepWithNext,keepLinesTogether"}})
            req.append({"updateTextStyle": {"range": {"startIndex": s, "endIndex": f}, "textStyle": {
                "fontSize": PT(10), "foregroundColor": GRIS, "italic": True}, "fields": "fontSize,foregroundColor,italic"}})
        if b["tipo"] in ("p", "h2"):
            for a, z, tipo in b["marcas"]:
                req.append({"updateTextStyle": {"range": {"startIndex": s + a, "endIndex": s + z},
                                                "textStyle": {tipo: True}, "fields": tipo}})
    if args.al_inicio:
        siguiente = next(e for e in body if "paragraph" in e and e["startIndex"] >= f
                         and e["paragraph"]["paragraphStyle"].get("namedStyleType") == "HEADING_1")
        req.append({"updateParagraphStyle": {"range": {"startIndex": siguiente["startIndex"],
                                                       "endIndex": siguiente["endIndex"]},
                                             "paragraphStyle": {"pageBreakBefore": True}, "fields": "pageBreakBefore"}})
    salida(args, req, d["revisionId"])


def fase_tablas(args, d, body, bl):
    tablas = {b["texto"]: b for b in bl if b["tipo"] == "tabla"}
    marcadores = [e for e in body if "paragraph" in e and texto_par(e).rstrip("\n") in tablas]
    req, hechas = [], []
    for e in sorted(marcadores, key=lambda e: -e["startIndex"]):
        b = tablas[texto_par(e).rstrip("\n")]
        s, f = e["startIndex"], e["endIndex"]
        filas = [[en_linea(c)[0] for c in fila] for fila in b["filas"]]
        R, C = len(filas), len(filas[0])
        cap = en_linea(b["md"])[0]
        S = s + 1
        fin = S + 2 + R * (2 * C + 1)
        grupo = [
            {"deleteContentRange": {"range": {"startIndex": s, "endIndex": f - 1}}},
            {"insertTable": {"rows": R, "columns": C, "location": {"index": s}}},
            {"insertText": {"location": {"index": fin}, "text": cap}},
            {"updateParagraphStyle": {"range": {"startIndex": fin, "endIndex": fin + len(cap) + 1}, "paragraphStyle": {
                "namedStyleType": "NORMAL_TEXT", "alignment": "CENTER", "indentFirstLine": PT(0), "indentStart": PT(0),
                "spaceAbove": PT(4), "spaceBelow": PT(10), "lineSpacing": 100, "keepWithNext": False,
                "keepLinesTogether": True},
                "fields": "namedStyleType,alignment,indentFirstLine,indentStart,spaceAbove,spaceBelow,lineSpacing,keepWithNext,keepLinesTogether"}},
            {"updateTextStyle": {"range": {"startIndex": fin, "endIndex": fin + len(cap)}, "textStyle": {
                "italic": True, "bold": False, "fontSize": PT(10.5)}, "fields": "italic,bold,fontSize"}},
        ]
        for r in range(R - 1, -1, -1):
            for c in range(C - 1, -1, -1):
                if filas[r][c]:
                    grupo.append({"insertText": {"location": {"index": S + 3 + r * (2 * C + 1) + 2 * c},
                                                 "text": filas[r][c]}})
        grupo += [
            {"updateParagraphStyle": {"range": {"startIndex": s, "endIndex": s + 1}, "paragraphStyle": {
                "namedStyleType": "NORMAL_TEXT", "alignment": "CENTER", "keepLinesTogether": True, "keepWithNext": True,
                "lineSpacing": 100, "spaceAbove": PT(0), "spaceBelow": PT(0), "indentFirstLine": PT(0)},
                "fields": "namedStyleType,alignment,keepLinesTogether,keepWithNext,lineSpacing,spaceAbove,spaceBelow,indentFirstLine"}},
            {"updateTextStyle": {"range": {"startIndex": s, "endIndex": s + 1}, "textStyle": {
                "fontSize": PT(4), "italic": True}, "fields": "fontSize,italic"}},
        ]
        if req and len(json.dumps(req + grupo, ensure_ascii=False, separators=(",", ":"))) > args.max_bytes:
            break
        req += grupo
        hechas.append(b["num"])
    quedan = [tablas[texto_par(e).rstrip("\n")]["num"] for e in marcadores]
    quedan = [n for n in quedan if n not in hechas]
    print("tablas en este lote:", ", ".join(reversed(hechas)), "| quedan:", ", ".join(sorted(quedan)) or "ninguna")
    salida(args, req, d["revisionId"], partir=False)


def fase_formato(args, d, body, bl):
    tablas = {b["num"]: b for b in bl if b["tipo"] == "tabla"}
    req = []
    for k, e in enumerate(body):
        if "table" not in e or "paragraph" not in body[k + 1]:
            continue
        m = re.match(r"(Tabla [\dA-Z]+\.\d+)\.", texto_par(body[k + 1]))
        if not m or m.group(1) not in tablas:
            continue
        b = tablas[m.group(1)]
        S, t = e["startIndex"], e["table"]
        R, C = t["rows"], t["columns"]
        filas = t["tableRows"]
        md = b["filas"]
        planas = [[en_linea(c)[0] for c in fila] for fila in md]
        assert [[texto_celda(c) for c in fila["tableCells"]] for fila in filas] == planas, b["num"]

        def rango(r, rs=1):
            return {"tableCellLocation": {"tableStartLocation": {"index": S}, "rowIndex": r, "columnIndex": 0},
                    "rowSpan": rs, "columnSpan": C}

        def borde(pt):
            return {"color": NEGRO, "width": PT(pt), "dashStyle": "SOLID"}

        def celda(r, c):
            return filas[r]["tableCells"][c]

        for c, w in enumerate(anchos(planas[0], planas[1:])):
            req.append({"updateTableColumnProperties": {"tableStartLocation": {"index": S}, "columnIndices": [c],
                        "tableColumnProperties": {"widthType": "FIXED_WIDTH", "width": PT(round(w, 1))},
                        "fields": "widthType,width"}})
        req.append({"updateTableRowStyle": {"tableStartLocation": {"index": S}, "rowIndices": list(range(R)),
                                            "tableRowStyle": {"preventOverflow": True}, "fields": "preventOverflow"}})
        req.append({"updateTableCellStyle": {"tableStartLocation": {"index": S}, "tableCellStyle": {
            "backgroundColor": {}, "borderTop": borde(0), "borderBottom": borde(0), "borderLeft": borde(0),
            "borderRight": borde(0), "contentAlignment": "TOP", "paddingTop": PT(1), "paddingBottom": PT(1),
            "paddingLeft": PT(4), "paddingRight": PT(4)},
            "fields": "backgroundColor,borderTop,borderBottom,borderLeft,borderRight,contentAlignment,"
                      "paddingTop,paddingBottom,paddingLeft,paddingRight"}})

        def estilo(rg, campos):
            req.append({"updateTableCellStyle": {"tableRange": rg, "tableCellStyle": campos, "fields": ",".join(campos)}})

        estilo(rango(0), {"borderTop": borde(1.25), "borderBottom": borde(0.6)})
        estilo(rango(1), {"borderTop": borde(0.6)})
        agrupada = any(not planas[r][0] for r in range(1, R))
        if agrupada:
            for r in range(2, R):
                if planas[r][0]:
                    estilo(rango(r), {"borderTop": borde(0.6)})
                    estilo(rango(r - 1), {"borderBottom": borde(0.6)})
        estilo(rango(R - 1), {"borderBottom": borde(1.25)})
        ini, fin = celda(0, 0)["startIndex"] + 1, celda(R - 1, C - 1)["endIndex"]
        req.append({"updateParagraphStyle": {"range": {"startIndex": ini, "endIndex": fin}, "paragraphStyle": {
            "namedStyleType": "NORMAL_TEXT", "alignment": "START", "spaceAbove": PT(1), "spaceBelow": PT(1)},
            "fields": "namedStyleType,alignment,spaceAbove,spaceBelow,lineSpacing,indentFirstLine,indentStart,"
                      "indentEnd,keepWithNext,keepLinesTogether"}})
        req.append({"updateTextStyle": {"range": {"startIndex": ini, "endIndex": fin}, "textStyle": {
            "fontSize": PT(10), "bold": False, "italic": False}, "fields": "fontSize,bold,italic"}})
        req.append({"updateTextStyle": {"range": {"startIndex": ini, "endIndex": celda(0, C - 1)["endIndex"]},
                                        "textStyle": {"bold": True}, "fields": "bold"}})
        numericas = [c for c in range(C) if any(planas[r][c] not in ("", "—") for r in range(1, R))
                     and all(NUM.match(planas[r][c]) for r in range(1, R) if planas[r][c] not in ("", "—"))]
        for r in range(R):
            bloque = []
            for c in numericas + [None]:
                if bloque and (c is None or c != bloque[-1] + 1):
                    req.append({"updateParagraphStyle": {"range": {
                        "startIndex": celda(r, bloque[0])["startIndex"] + 1, "endIndex": celda(r, bloque[-1])["endIndex"]},
                        "paragraphStyle": {"alignment": "END"}, "fields": "alignment"}})
                    bloque = []
                if c is not None:
                    bloque.append(c)
        for r in range(R):
            for c in range(C):
                s0 = celda(r, c)["content"][0]["startIndex"]
                for a, z, tipo in en_linea(md[r][c])[1]:
                    req.append({"updateTextStyle": {"range": {"startIndex": s0 + a, "endIndex": s0 + z},
                                                    "textStyle": {tipo: True}, "fields": tipo}})
        print(f"{b['num']}: {R}x{C}, numericas {numericas}, agrupada {agrupada}")
    salida(args, req, d["revisionId"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fase", choices=["texto", "estilos", "tablas", "formato"])
    ap.add_argument("lectura")
    ap.add_argument("salida")
    ap.add_argument("--desde", default="## 4.4.")
    ap.add_argument("--hasta", default=None)
    ap.add_argument("--antes", default="Capítulo 5")
    ap.add_argument("--al-final", action="store_true", help="insertar al final del Doc (anexos)")
    ap.add_argument("--al-inicio", action="store_true", help="insertar al comienzo del Doc (resumen)")
    ap.add_argument("--max-bytes", type=int, default=24000)
    ap.add_argument("--parte", type=int, default=1)
    a = ap.parse_args()
    d, body = leer(a.lectura)
    bl = bloques(a.desde, a.hasta)
    {"texto": fase_texto, "estilos": fase_estilos, "tablas": fase_tablas, "formato": fase_formato}[a.fase](a, d, body, bl)
