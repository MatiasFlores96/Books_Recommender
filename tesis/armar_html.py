"""Convierte tesis/borrador.md en HTML para crear la tesis en Google Docs
(2026-10-13).

Drive convierte el HTML en un documento de Google con estilos nativos. El
estilo copia el de su tesis de maestria (el mismo de armar_docx.py): Times New
Roman 12 justificado con sangria de primera linea e interlineado 1,15, titulos
de capitulo y seccion, tablas con encabezado azul y filas alternadas, epigrafe
de tabla arriba y de figura abajo, referencias con sangria francesa.

Diferencias con el Word de respaldo:
  - no lleva las notas internas (::nota);
  - agrega los capitulos que faltan escribir (2, 5, 6 y anexos) como titulos
    vacios, en su lugar, para que el documento tenga la estructura completa;
  - las figuras quedan como un renglon "[Imagen: archivo]" sobre su epigrafe:
    Drive no recibe imagenes por esta via y se insertan a mano.

Uso:  python tesis/armar_html.py   ->  tesis/borrador_google.html
"""

import html
import re
from pathlib import Path

AQUI = Path(__file__).resolve().parent
FUENTE = AQUI / "borrador.md"
SALIDA = AQUI / "borrador_google.html"
ANCHO_TABLA = 468  # 6,5 pulgadas, en puntos
SUPER = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "−0123456789")
# capitulos que todavia no tienen texto: (antes de este capitulo, titulo)
PENDIENTES = [
    ("# Capítulo 3", "Capítulo 2 - Estado de la Cuestión"),
    ("# Capítulo 7", "Capítulo 5 - Discusión"),
    ("# Capítulo 7", "Capítulo 6 - Conclusiones"),
]
CSS = """
body{font-family:"Times New Roman";font-size:12pt}
h1{font-family:"Times New Roman";font-size:14pt;font-weight:bold;color:#000000;margin:0 0 12pt 0}
h2{font-family:"Times New Roman";font-size:12pt;font-weight:bold;color:#000000;margin:12pt 0 6pt 0}
p.n{font-family:"Times New Roman";font-size:12pt;text-align:justify;text-indent:0.9cm;line-height:1.15;margin:0 0 6pt 0}
li{font-family:"Times New Roman";font-size:12pt;text-align:justify;line-height:1.15;margin:0 0 3pt 0}
p.cap{font-family:"Times New Roman";font-size:10.5pt;font-style:italic;text-align:center;margin:6pt 0 4pt 0}
p.fig{font-family:"Times New Roman";font-size:10pt;text-align:center;color:#595959;margin:6pt 0 2pt 0}
p.fcap{font-family:"Times New Roman";font-size:10pt;font-style:italic;text-align:center;color:#595959;margin:2pt 0 10pt 0}
p.ref{font-family:"Times New Roman";font-size:12pt;text-align:justify;margin:0 0 4pt 0.9cm;text-indent:-0.9cm}
table{border-collapse:collapse}
td{border:1px solid #000000;padding:1pt 4pt;font-family:"Times New Roman";font-size:10pt;vertical-align:middle}
td.h{background-color:#2E74B5;color:#FFFFFF;font-weight:bold;text-align:center}
td.a{background-color:#DEEAF6}
""".strip()


def en_linea(texto: str) -> str:
    """Markdown en linea -> HTML: **negrita**, *cursiva*, 10⁻⁵ como superindice."""
    t = html.escape(texto, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    return re.sub(r"10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "10<sup>" + m.group(1).translate(SUPER) + "</sup>", t)


def ancho_pt(texto, negrita=False):
    em = sum(0.74 if c.isupper() or c in "@%&mw—" else 0.3 if c in ".,;:()[]|!'ijlrtf " else 0.5
             for c in texto)
    return em * 10 * (1.1 if negrita else 1.0)


def anchos(encabezado, cuerpo):
    """Mismo reparto de columnas que armar_docx.py."""
    n = len(encabezado)
    minimos = [max([ancho_pt(w, True) for w in encabezado[j].replace("*", "").split()]
                   + [ancho_pt(w) for f in cuerpo for w in f[j].replace("*", "").split()], default=20) + 12
               for j in range(n)]
    deseos = []
    for j in range(n):
        celdas = [f[j].replace("*", "") for f in cuerpo if f[j]]
        deseos.append(max(sum(ancho_pt(c) for c in celdas) / max(len(celdas), 1) + 12, minimos[j]))
    if sum(deseos) <= ANCHO_TABLA:
        return [d * ANCHO_TABLA / sum(deseos) for d in deseos]
    if sum(minimos) < ANCHO_TABLA:
        falta = [d - m for d, m in zip(deseos, minimos)]
        return [m + (ANCHO_TABLA - sum(minimos)) * f / sum(falta) for m, f in zip(minimos, falta)]
    return [m * ANCHO_TABLA / sum(minimos) for m in minimos]


def tabla(filas_md):
    filas = [[c.strip() for c in f.strip().strip("|").split("|")] for f in filas_md]
    encabezado, cuerpo = filas[0], filas[2:]
    out = ['<table style="width:%dpt">' % ANCHO_TABLA]
    out.append("".join('<col style="width:%.0fpt">' % a for a in anchos(encabezado, cuerpo)))
    out.append("<tr>" + "".join(f'<td class="h">{en_linea(c)}</td>' for c in encabezado) + "</tr>")
    for i, fila in enumerate(cuerpo):
        celdas = []
        for j, c in enumerate(fila):
            if not c:
                continue  # lo cubre el rowspan de la celda de arriba
            span = 1
            while i + span < len(cuerpo) and not cuerpo[i + span][j]:
                span += 1
            clase = ' class="a"' if i % 2 == 0 else ""
            rs = f' rowspan="{span}"' if span > 1 else ""
            celdas.append(f"<td{clase}{rs}>{en_linea(c)}</td>")
        out.append("<tr>" + "".join(celdas) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def convertir() -> str:
    lineas = FUENTE.read_text(encoding="utf-8").splitlines()
    cuerpo, parrafo, lista = [], [], []
    en_bibliografia = False

    def volcar():
        if parrafo:
            cuerpo.append(f'<p class="n">{en_linea(" ".join(parrafo))}</p>')
            parrafo.clear()
        if lista:
            cuerpo.append("<ul>" + "".join(f"<li>{en_linea(x)}</li>" for x in lista) + "</ul>")
            lista.clear()

    i = 0
    while i < len(lineas):
        linea = lineas[i].rstrip()
        for antes, titulo in PENDIENTES:
            if linea.startswith(antes) and f">{titulo}<" not in "".join(cuerpo):
                volcar()
                cuerpo.append(f"<h1>{en_linea(titulo)}</h1>")
        if not linea.strip():
            volcar()
        elif linea.startswith("::nota "):
            volcar()
        elif linea.startswith("# "):
            volcar()
            cuerpo.append(f"<h1>{en_linea(linea[2:])}</h1>")
            en_bibliografia = "Bibliograf" in linea
        elif linea.startswith("## "):
            volcar()
            cuerpo.append(f"<h2>{en_linea(linea[3:])}</h2>")
        elif linea.startswith("- "):
            if parrafo:
                cuerpo.append(f'<p class="n">{en_linea(" ".join(parrafo))}</p>')
                parrafo.clear()
            lista.append(linea[2:])
        elif linea.startswith("::tabla "):
            volcar()
            cuerpo.append(f'<p class="cap">{en_linea(linea[len("::tabla "):])}</p>')
            filas = []
            while i + 1 < len(lineas) and lineas[i + 1].strip().startswith("|"):
                i += 1
                filas.append(lineas[i])
            cuerpo.append(tabla(filas))
        elif linea.startswith("::figura "):
            volcar()
            ruta, texto = [x.strip() for x in linea[len("::figura "):].split("|", 1)]
            cuerpo.append(f'<p class="fig">[Imagen: {html.escape(Path(ruta).name)}]</p>')
            cuerpo.append(f'<p class="fcap">{en_linea(texto)}</p>')
        elif en_bibliografia and re.match(r"\[\d+\]", linea):
            volcar()
            cuerpo.append(f'<p class="ref">{en_linea(linea)}</p>')
        else:
            if lista:
                volcar()
            parrafo.append(linea.strip())
        i += 1
    volcar()
    cuerpo.append("<h1>Apéndices o Anexos</h1>")
    return ('<html><head><meta charset="utf-8"><style>' + CSS + "</style></head><body>\n"
            + "\n".join(cuerpo) + "\n</body></html>\n")


if __name__ == "__main__":
    texto = convertir()
    SALIDA.write_text(texto, encoding="utf-8")
    print(f"Guardado en {SALIDA} ({len(texto.encode('utf-8')) / 1024:.0f} KB, {len(texto)} caracteres)")
