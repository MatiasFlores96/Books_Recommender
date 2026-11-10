"""Renumera las referencias de la tesis por orden de primera aparición (2026-10-15).

IEEE numera las referencias según su primera cita en el documento. Al escribir
un capítulo que va antes de otros ya escritos (el Cap. 2 antes del 3), las
citas de los capítulos siguientes se corren. Este script:

  1. lee el registro (informes/referencias_tesis.md): número viejo -> clave
     y texto de cada referencia, más las referencias nuevas de NUEVAS;
  2. en tesis/borrador.md, pasa cada cita numérica "[n]" a su clave y deja las
     citas por clave "[@Clave]" que traen los capítulos nuevos;
  3. numera las claves por primera aparición (Cap. 1 -> Cap. 6) y reescribe
     las citas y la bibliografía del Cap. 7 en ese orden;
  4. actualiza el registro (tabla de referencias, secciones con sus citas y
     la tabla "número viejo -> nuevo");
  5. deja en SALIDA_DOC los lotes para el Google Doc: los replaceAllText que
     llevan cada número viejo al nuevo (en dos pasadas, para que un número ya
     reemplazado no se vuelva a reemplazar) y el texto de la bibliografía nueva.

Uso:  python tesis/renumerar_referencias.py SALIDA_DOC_DIR [--simular]
"""

import json
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
BORRADOR = RAIZ / "tesis" / "borrador.md"
REGISTRO = RAIZ / "informes" / "referencias_tesis.md"

NUEVAS = {
    "Adomavicius2005": "G. Adomavicius y A. Tuzhilin, “Toward the next generation of recommender systems: A survey of the state-of-the-art and possible extensions,” IEEE Transactions on Knowledge and Data Engineering, vol. 17, no. 6, pp. 734–749, 2005.",
    "ParkTuzhilin2008": "Y.-J. Park y A. Tuzhilin, “The long tail of recommender systems and how to leverage it,” en Proc. 2nd ACM Conf. Recommender Systems (RecSys), Lausana, Suiza, 2008, pp. 11–18.",
    "Goldberg1992": "D. Goldberg, D. Nichols, B. M. Oki, y D. Terry, “Using collaborative filtering to weave an information tapestry,” Communications of the ACM, vol. 35, no. 12, pp. 61–70, 1992.",
    "Resnick1994": "P. Resnick, N. Iacovou, M. Suchak, P. Bergstrom, y J. Riedl, “GroupLens: An open architecture for collaborative filtering of netnews,” en Proc. 1994 ACM Conf. Computer Supported Cooperative Work (CSCW), Chapel Hill, NC, EE. UU., 1994, pp. 175–186.",
    "Zhang2019": "S. Zhang, L. Yao, A. Sun, y Y. Tay, “Deep learning based recommender system: A survey and new perspectives,” ACM Computing Surveys, vol. 52, no. 1, pp. 1–38, 2019.",
    "Rendle2020": "S. Rendle, W. Krichene, L. Zhang, y J. Anderson, “Neural collaborative filtering vs. matrix factorization revisited,” en Proc. 14th ACM Conf. Recommender Systems (RecSys), 2020, pp. 240–248.",
    "Huang2013": "P.-S. Huang, X. He, J. Gao, L. Deng, A. Acero, y L. Heck, “Learning deep structured semantic models for web search using clickthrough data,” en Proc. 22nd ACM Int. Conf. Information and Knowledge Management (CIKM), San Francisco, CA, EE. UU., 2013, pp. 2333–2338.",
    "Lops2011": "P. Lops, M. de Gemmis, y G. Semeraro, “Content-based recommender systems: State of the art and trends,” en Recommender Systems Handbook, F. Ricci, L. Rokach, B. Shapira, y P. B. Kantor, Eds. Boston, MA, EE. UU.: Springer, 2011, pp. 73–105.",
    "SparckJones1972": "K. Spärck Jones, “A statistical interpretation of term specificity and its application in retrieval,” Journal of Documentation, vol. 28, no. 1, pp. 11–21, 1972.",
    "Devlin2019": "J. Devlin, M.-W. Chang, K. Lee, y K. Toutanova, “BERT: Pre-training of deep bidirectional transformers for language understanding,” en Proc. 2019 Conf. North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT), Minneapolis, MN, EE. UU., 2019, pp. 4171–4186.",
    "McAuley2013": "J. McAuley y J. Leskovec, “Hidden factors and hidden topics: Understanding rating dimensions with review text,” en Proc. 7th ACM Conf. Recommender Systems (RecSys), Hong Kong, China, 2013, pp. 165–172.",
    "Zheng2017": "L. Zheng, V. Noroozi, y P. S. Yu, “Joint deep modeling of users and items using reviews for recommendation,” en Proc. 10th ACM Int. Conf. Web Search and Data Mining (WSDM), Cambridge, Reino Unido, 2017, pp. 425–434.",
    "Sachdeva2020": "N. Sachdeva y J. McAuley, “How useful are reviews for recommendation? A critical review and potential improvements,” en Proc. 43rd Int. ACM SIGIR Conf. Research and Development in Information Retrieval, 2020, pp. 1845–1848.",
    "Kula2015": "M. Kula, “Metadata embeddings for user and item cold-start recommendations,” en Proc. 2nd Workshop on New Trends on Content-Based Recommender Systems (CBRecSys), Viena, Austria, 2015, pp. 14–21.",
    "Herlocker2004": "J. L. Herlocker, J. A. Konstan, L. G. Terveen, y J. T. Riedl, “Evaluating collaborative filtering recommender systems,” ACM Transactions on Information Systems, vol. 22, no. 1, pp. 5–53, 2004.",
}
CITA_NUM = re.compile(r"\[(\d+)\]")
CITA_CLAVE = re.compile(r"\[@(\w+)\]")


def leer_registro():
    """N° viejo -> (clave, texto) de la tabla de referencias del registro."""
    viejo = {}
    for linea in REGISTRO.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| (\d+) \| (\w+) \| (\w+) \| (.+?) \| ([\d.]+) \|(.*)\|$", linea)
        if m:
            viejo[int(m.group(1))] = (m.group(3), m.group(4))
    return viejo


def main(salida_doc, simular):
    viejo = leer_registro()
    texto_ref = {clave: txt for clave, txt in viejo.values()} | NUEVAS
    num_a_clave = {n: c for n, (c, _) in viejo.items()}
    b = BORRADOR.read_text(encoding="utf-8")
    i7 = b.index("# Capítulo 7 - Bibliografía")
    cuerpo, biblio = b[:i7], b[i7:]
    # 1. citas numéricas -> clave (solo en el cuerpo; la bibliografía se rehace)
    cuerpo = CITA_NUM.sub(lambda m: f"[@{num_a_clave[int(m.group(1))]}]", cuerpo)
    # 2. numeración por primera aparición
    orden = []
    for clave in CITA_CLAVE.findall(cuerpo):
        if clave not in orden:
            orden.append(clave)
    faltan = [c for c in orden if c not in texto_ref]
    assert not faltan, f"referencias sin texto: {faltan}"
    nuevo = {c: i + 1 for i, c in enumerate(orden)}
    sin_cita = [c for c in texto_ref if c not in nuevo]
    cuerpo = CITA_CLAVE.sub(lambda m: f"[{nuevo[m.group(1)]}]", cuerpo)
    biblio_nueva = "# Capítulo 7 - Bibliografía\n\n" + "\n\n".join(
        f"[{nuevo[c]}] {texto_ref[c]}" for c in orden) + "\n"
    # el borrador termina en la bibliografía: lo que venga después del Cap. 7 se conserva
    resto = ""
    m = re.search(r"\n# (?!Capítulo 7)", biblio)
    if m:
        resto = biblio[m.start():]
    mapa = {n: nuevo[c] for n, (c, _) in viejo.items() if c in nuevo}
    cambios = {n: m for n, m in mapa.items() if n != m}
    print(f"referencias: {len(orden)} (antes {len(viejo)}) | cambian de número: {len(cambios)} | sin cita: {sin_cita}")
    for n in sorted(cambios):
        print(f"  [{n}] -> [{cambios[n]}]  {num_a_clave[n]}")
    if simular:
        return
    BORRADOR.write_text(cuerpo + biblio_nueva + resto, encoding="utf-8")
    # 3. lotes para el Google Doc
    salida_doc = Path(salida_doc)
    salida_doc.mkdir(parents=True, exist_ok=True)
    req = [{"replaceAllText": {"containsText": {"text": f"[{n}]", "matchCase": True},
                               "replaceText": f"[#{m}#]"}} for n, m in sorted(cambios.items())]
    req += [{"replaceAllText": {"containsText": {"text": f"[#{m}#]", "matchCase": True},
                                "replaceText": f"[{m}]"}} for m in sorted(set(cambios.values()))]
    (salida_doc / "renumerar_citas.json").write_text(json.dumps({"requests": req}, ensure_ascii=False), encoding="utf-8")
    (salida_doc / "bibliografia.txt").write_text(
        "\n".join(f"[{nuevo[c]}] {texto_ref[c]}" for c in orden), encoding="utf-8")
    actualizar_registro(orden, nuevo, texto_ref, viejo, cambios)


def actualizar_registro(orden, nuevo, texto_ref, viejo, cambios):
    s = REGISTRO.read_text(encoding="utf-8")
    b = BORRADOR.read_text(encoding="utf-8")
    # primera cita y otras secciones de cada clave, recorriendo las secciones del borrador
    secciones, actual = {}, None
    for linea in b[:b.index("# Capítulo 7")].splitlines():
        m = re.match(r"## (\d+\.\d+)\.", linea)
        if m:
            actual = m.group(1)
        if actual:
            for n in CITA_NUM.findall(linea):
                secciones.setdefault(int(n), [])
                if actual not in secciones[int(n)]:
                    secciones[int(n)].append(actual)
    clave_de = {v: k for k, v in nuevo.items()}
    filas = ["| N° | Estado | Clave | Referencia (IEEE) | Primera cita | También en |", "|---|---|---|---|---|---|"]
    for n in range(1, len(orden) + 1):
        sec = secciones.get(n, ["—"])
        filas.append(f"| {n} | estable | {clave_de[n]} | {texto_ref[clave_de[n]]} | {sec[0]} | {', '.join(sec[1:])} |")
    i = s.index("## Referencias\n")
    j = s.index("## Secciones entregadas")
    s = s[:i] + "## Referencias\n\n" + "\n".join(filas) + "\n\n" + s[j:]
    # secciones con sus citas (se conservan las notas, sin las menciones a números provisorios)
    i = s.index("## Secciones entregadas")
    j = s.index("## Tablas y figuras")
    notas = {}
    for linea in s[i:j].splitlines():
        m = re.match(r"\| ([\d.]+(?: \(.*?\))?) \| .*? \| (.*) \|$", linea)
        if m:
            nota = re.sub(r"^(Provisori[oa]s?|Números pendientes)[^;.]*[;.:]?\s*", "", m.group(2).strip())
            notas[m.group(1).split(" ")[0]] = nota
    por_seccion = {}
    for n, secs in secciones.items():
        for sec in secs:
            por_seccion.setdefault(sec, []).append(n)
    todas = []
    for linea in b[:b.index("# Capítulo 7")].splitlines():
        m = re.match(r"## (\d+\.\d+)\.", linea)
        if m:
            todas.append(m.group(1))
    filas = ["| Sección | Citas | Nota |", "|---|---|---|"]
    for sec in todas:
        ns = sorted(por_seccion.get(sec, []))
        filas.append(f"| {sec} | {', '.join(f'[{n}]' for n in ns) or '—'} | {notas.get(sec, '')} |")
    s = s[:i] + "## Secciones entregadas\n\n" + "\n".join(filas) + "\n\n" + s[j:]
    # tabla de cambios de numeración
    filas = ["", "**2026-10-15, Cap. 2 escrito:** las referencias del Cap. 3 en adelante se",
             "corren. Número viejo → nuevo (las [1]–[7] no cambian):", "",
             "| Viejo | Nuevo | Clave |", "|---|---|---|"]
    filas += [f"| [{n}] | [{m}] | {viejo[n][0]} |" for n, m in sorted(cambios.items())]
    s = s.rstrip("\n") + "\n" + "\n".join(filas) + "\n"
    s = s.replace("Referencias: ninguno por ahora.\n", "")
    REGISTRO.write_text(s, encoding="utf-8")
    print("registro actualizado")


if __name__ == "__main__":
    main(sys.argv[1], "--simular" in sys.argv)
