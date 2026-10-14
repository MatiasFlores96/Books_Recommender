"""Arma tesis/borrador_tesis.docx a partir de tesis/borrador.md (2026-09-23).

Es un RESPALDO de las secciones ya entregadas, no el documento de trabajo
(el de Matt). Imita el formato de su tesis de maestria anterior (ITBA): Times
New Roman 12 justificado con sangria de primera linea, titulos numerados,
tablas con encabezado azul y epigrafe arriba, figuras con epigrafe abajo, pie
de pagina con "Tesis de Maestria en Ciencia de Datos" y el numero de pagina.

Formato de borrador.md (un subconjunto de Markdown):
    # Capitulo N - Titulo           -> titulo de capitulo (salto de pagina antes)
    ## N.N. Titulo                  -> titulo de seccion
    parrafos separados por una linea en blanco
    - item                          -> vinetas
    ::tabla <epigrafe>              -> seguido de una tabla Markdown (| a | b |)
    ::figura <ruta> | <epigrafe>    -> imagen (ruta relativa a este archivo)
    ::nota <texto>                  -> nota interna, gris y en cursiva
    [n] referencia                  -> en el Capitulo 7, con sangria francesa
    *cursiva*, **negrita**; "10⁻⁵" se escribe como superindice.
Una celda vacia de tabla se combina con la de arriba (filas agrupadas).

Uso:  python tesis/armar_docx.py
"""

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

AQUI = Path(__file__).resolve().parent
FUENTE = AQUI / "borrador.md"
SALIDA = AQUI / "borrador_tesis.docx"

FUENTE_TEXTO = "Times New Roman"
AZUL_ENCABEZADO = "2E74B5"
AZUL_FILA = "DEEAF6"
GRIS = RGBColor(0x59, 0x59, 0x59)
SUPER = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "−0123456789")


# ---------------------------------------------------------------- estilos
def fijar_fuente(estilo_o_run, nombre=FUENTE_TEXTO):
    elem = estilo_o_run.element
    rpr = elem.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    # los estilos de titulo del template usan fuentes del TEMA (asciiTheme...),
    # que pisan a ascii/hAnsi: hay que sacarlas para que tome Times
    for atr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(atr)) is not None:
            del rfonts.attrib[qn(atr)]
    for atr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(atr), nombre)


def preparar_estilos(doc):
    normal = doc.styles["Normal"]
    normal.font.name = FUENTE_TEXTO
    normal.font.size = Pt(12)
    fijar_fuente(normal)
    pf = normal.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.first_line_indent = Cm(0.9)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.15

    for nombre, tam, antes, despues in [("Heading 1", 14, 0, 12), ("Heading 2", 12, 12, 6)]:
        h = doc.styles[nombre]
        h.font.name = FUENTE_TEXTO
        h.font.size = Pt(tam)
        h.font.bold = True
        h.font.italic = False
        h.font.color.rgb = RGBColor(0, 0, 0)
        fijar_fuente(h)
        h.paragraph_format.space_before = Pt(antes)
        h.paragraph_format.space_after = Pt(despues)
        h.paragraph_format.first_line_indent = Cm(0)
        h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        h.paragraph_format.keep_with_next = True

    lista = doc.styles["List Bullet"]
    lista.font.name = FUENTE_TEXTO
    lista.font.size = Pt(12)
    fijar_fuente(lista)
    lista.paragraph_format.first_line_indent = None
    lista.paragraph_format.space_after = Pt(3)
    lista.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def preparar_pagina(doc):
    s = doc.sections[0]
    s.page_width, s.page_height = Inches(8.5), Inches(11)
    for lado in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(s, lado, Inches(1))
    pie = s.footer.paragraphs[0]
    pie.paragraph_format.first_line_indent = Cm(0)
    pie.paragraph_format.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
    # linea superior del pie, como en la tesis anterior
    ppr = pie._p.get_or_add_pPr()
    bordes = OxmlElement("w:pBdr")
    arriba = OxmlElement("w:top")
    for k, v in (("w:val", "single"), ("w:sz", "8"), ("w:space", "4"), ("w:color", "000000")):
        arriba.set(qn(k), v)
    bordes.append(arriba)
    ppr.append(bordes)
    r = pie.add_run("Tesis de Maestría en Ciencia de Datos")
    r.italic = True
    r.font.size = Pt(10)
    fijar_fuente(r, "Calibri")
    # el estilo Footer trae tabulaciones al centro y a la derecha: dos saltos
    pie.add_run("\t\t")
    campo = OxmlElement("w:fldSimple")
    campo.set(qn("w:instr"), "PAGE")
    rr = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    rr.append(t)
    campo.append(rr)
    pie._p.append(campo)


# ---------------------------------------------------------------- texto con formato
def agregar_texto(parrafo, texto, tam=None, color=None, cursiva_base=False, negrita_base=False):
    """*cursiva*, **negrita** y 10⁻⁵ como superindice."""
    for trozo in re.split(r"(\*\*.+?\*\*|\*.+?\*)", texto):
        if not trozo:
            continue
        negrita = trozo.startswith("**") and trozo.endswith("**") and len(trozo) > 4
        cursiva = not negrita and trozo.startswith("*") and trozo.endswith("*") and len(trozo) > 2
        limpio = trozo[2:-2] if negrita else trozo[1:-1] if cursiva else trozo
        for pedazo in re.split(r"(10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", limpio):
            if not pedazo:
                continue
            m = re.fullmatch(r"10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", pedazo)
            partes = [("10", False), (m.group(1).translate(SUPER), True)] if m else [(pedazo, False)]
            for txt, sup in partes:
                run = parrafo.add_run(txt)
                run.bold = (negrita or negrita_base) or None
                run.italic = (cursiva or cursiva_base) or None
                run.font.superscript = sup or None
                if tam:
                    run.font.size = Pt(tam)
                if color:
                    run.font.color.rgb = color


ANCHO_TABLA = 468  # 6,5 pulgadas, en puntos
MARGEN_CELDA = 12  # margenes internos izquierdo + derecho de una celda


def ancho_pt(texto, tam=10, negrita=False):
    """Ancho aproximado de un texto en Times, en puntos. Alcanza para repartir
    columnas: una mayuscula o una arroba ocupan bastante mas que un digito."""
    em = sum(0.74 if c.isupper() or c in "@%&mw—" else 0.3 if c in ".,;:()[]|!'ijlrtf " else 0.5
             for c in texto)
    return em * tam * (1.1 if negrita else 1.0)


def sombrear(celda, color):
    tcpr = celda._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcpr.append(shd)


def epigrafe(doc, texto, arriba):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(6 if arriba else 2)
    p.paragraph_format.space_after = Pt(4 if arriba else 10)
    p.paragraph_format.keep_with_next = arriba
    # un epigrafe largo no se parte entre paginas (el de la Tabla 4.3 dejaba
    # dos lineas al pie y el resto arriba de la tabla)
    p.paragraph_format.keep_together = True
    agregar_texto(p, texto, tam=10.5 if arriba else 10, color=None if arriba else GRIS, cursiva_base=True)


def tabla(doc, filas_md):
    filas = [[c.strip() for c in f.strip().strip("|").split("|")] for f in filas_md]
    encabezado, cuerpo = filas[0], [f for f in filas[2:]]
    t = doc.add_table(rows=1 + len(cuerpo), cols=len(encabezado))
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, txt in enumerate(encabezado):
        c = t.cell(0, j)
        sombrear(c, AZUL_ENCABEZADO)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(0)
        # el encabezado no queda solo al pie de una pagina
        p.paragraph_format.keep_with_next = True
        # negrita de base y no envolviendo en **...**: con una cursiva adentro
        # ("*Hit*@10 frio") el envoltorio dejaba los asteriscos a la vista
        agregar_texto(p, txt, tam=10, color=RGBColor(0xFF, 0xFF, 0xFF), negrita_base=True)
    # filas del encabezado se repiten si la tabla corta de pagina
    trpr = t.rows[0]._tr.get_or_add_trPr()
    rep = OxmlElement("w:tblHeader")
    rep.set(qn("w:val"), "true")
    trpr.append(rep)
    # anchos por columna, en puntos: cada columna recibe al menos su palabra
    # mas larga (si no, Word la corta: "NDCG@" / "10"), y el lugar que sobra
    # se reparte segun el largo medio de sus celdas no vacias
    n = len(encabezado)
    def minimo(j):
        enc = [ancho_pt(w, negrita=True) for w in encabezado[j].replace("*", "").split()]
        cue = [ancho_pt(w) for f in cuerpo for w in f[j].replace("*", "").split()]
        return max(enc + cue, default=20) + MARGEN_CELDA
    def deseado(j):
        celdas = [f[j].replace("*", "") for f in cuerpo if f[j]]
        return sum(ancho_pt(c) for c in celdas) / max(len(celdas), 1) + MARGEN_CELDA
    minimos = [minimo(j) for j in range(n)]
    deseos = [max(deseado(j), minimos[j]) for j in range(n)]
    if sum(deseos) <= ANCHO_TABLA:
        anchos = [d * ANCHO_TABLA / sum(deseos) for d in deseos]
    elif sum(minimos) < ANCHO_TABLA:
        falta = [d - m for d, m in zip(deseos, minimos)]
        extra = ANCHO_TABLA - sum(minimos)
        anchos = [m + extra * f / sum(falta) for m, f in zip(minimos, falta)]
    else:
        anchos = [m * ANCHO_TABLA / sum(minimos) for m in minimos]
    t.autofit = False
    for j, ancho in enumerate(anchos):
        for fila_t in t.rows:
            fila_t.cells[j].width = Pt(ancho)
    for fila_t in t.rows:
        # una fila no se corta entre paginas
        trpr_f = fila_t._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        cs.set(qn("w:val"), "true")
        trpr_f.append(cs)
    for i, fila in enumerate(cuerpo, start=1):
        for j, txt in enumerate(fila):
            c = t.cell(i, j)
            if i % 2 == 1:
                sombrear(c, AZUL_FILA)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            agregar_texto(p, txt, tam=10)
    # celdas vacias: se combinan con la ultima no vacia de arriba (grupos). La
    # fila i de la tabla es cuerpo[i - 1]; un grupo va de i hasta `fin`.
    for j in range(len(encabezado)):
        i = 1
        while i <= len(cuerpo):
            fin = i
            while fin < len(cuerpo) and not cuerpo[fin][j]:
                fin += 1
            if fin > i:
                t.cell(i, j).merge(t.cell(fin, j)).vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            i = fin + 1
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def nota(doc, texto):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    agregar_texto(p, f"[{texto}]", tam=10, color=GRIS, cursiva_base=True)


def referencia(doc, texto):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.9)
    p.paragraph_format.first_line_indent = Cm(-0.9)
    p.paragraph_format.space_after = Pt(4)
    agregar_texto(p, texto)


# ---------------------------------------------------------------- armado
def armar():
    doc = Document()
    preparar_estilos(doc)
    preparar_pagina(doc)
    lineas = FUENTE.read_text(encoding="utf-8").splitlines()
    en_bibliografia = False
    primer_capitulo = True
    parrafo = []

    def volcar():
        if parrafo:
            p = doc.add_paragraph()
            agregar_texto(p, " ".join(parrafo))
            parrafo.clear()

    i = 0
    while i < len(lineas):
        linea = lineas[i].rstrip()
        if not linea.strip():
            volcar()
        elif linea.startswith("# "):
            volcar()
            h = doc.add_heading(level=1)
            agregar_texto(h, linea[2:])
            h.paragraph_format.page_break_before = not primer_capitulo
            primer_capitulo = False
            en_bibliografia = "Bibliograf" in linea
        elif linea.startswith("## "):
            volcar()
            agregar_texto(doc.add_heading(level=2), linea[3:])
        elif linea.startswith("- "):
            volcar()
            agregar_texto(doc.add_paragraph(style="List Bullet"), linea[2:])
        elif linea.startswith("::nota "):
            volcar()
            nota(doc, linea[len("::nota "):])
        elif linea.startswith("::tabla "):
            volcar()
            epigrafe(doc, linea[len("::tabla "):], arriba=True)
            filas = []
            while i + 1 < len(lineas) and lineas[i + 1].strip().startswith("|"):
                i += 1
                filas.append(lineas[i])
            tabla(doc, filas)
        elif linea.startswith("::figura "):
            volcar()
            ruta, texto = [x.strip() for x in linea[len("::figura "):].split("|", 1)]
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str((AQUI / ruta).resolve()), width=Inches(6.3))
            epigrafe(doc, texto, arriba=False)
        elif en_bibliografia and re.match(r"\[\d+\]", linea):
            volcar()
            referencia(doc, linea)
        else:
            parrafo.append(linea.strip())
        i += 1
    volcar()
    doc.save(SALIDA)
    print(f"Guardado en {SALIDA}")


if __name__ == "__main__":
    armar()
