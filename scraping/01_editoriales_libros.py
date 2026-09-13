import requests
import lxml.html

import sqlite3
import random
import time

headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36"}

SLEEP_BETWEEN_REQUESTS = 0.5

# Modo incremental (para refreshes futuros, no para esta corrida): si dos
# paginas seguidas no aportan ningun libro nuevo, se asume que el resto de la
# paginacion tampoco trae novedades y se corta ahi. Es una heuristica --
# asume que los libros nuevos de una editorial tienden a aparecer agrupados
# en vez de dispersos al azar en la paginacion (no verificado contra el sort
# real del sitio). Dejar en False para una re-recorrida completa y confiable
# como la de hoy (2026-08-31); poner en True para pasadas de refresh rapidas
# una vez que se valide el supuesto.
MODO_INCREMENTAL = False
PAGINAS_SIN_NOVEDAD_PARA_CORTAR = 2

con = sqlite3.connect("data.db")
cur = con.cursor()

while True:
    res = con.execute("SELECT url FROM editoriales WHERE checked = 0 ORDER BY url")

    rows = [row[0] for row in res.fetchall()]
    if len(rows) == 0:
        break

    url = rows[random.randint(0, len(rows)-1)]
    print("update editoriales libros", url, len(rows), end="")

    paginas_sin_novedad = 0
    for p in range(1, 302):
        print(f".{p}.", end="", flush=True)
        res = requests.get(url + f"?sort=&page={p}", headers=headers, timeout=10)
        tree = lxml.html.fromstring(res.text)

        ahrefs = tree.xpath("//div[@class='item']//a/@href")
        if not ahrefs:
           break

        nuevos_en_pagina = 0
        for ahref in ahrefs:
            if ahref.endswith("#resumen") or ahref.endswith("#comentarios") or ahref.startswith("https://quelibroleo.com/autores/") or ahref.startswith("https://quelibroleo.com/editoriales") or ahref.startswith("#"):
                continue

            id_libro = ahref.replace("https://quelibroleo.com/", "")

            cur.execute("SELECT 1 FROM libros WHERE id_libro = ?", [id_libro])
            if cur.fetchone() is None:
                nuevos_en_pagina += 1
            _ = con.execute("INSERT OR IGNORE INTO libros(id_libro) VALUES (?)", [id_libro])
            con.commit()

        if len(ahrefs) < 10:
            break

        if MODO_INCREMENTAL:
            paginas_sin_novedad = paginas_sin_novedad + 1 if nuevos_en_pagina == 0 else 0
            if paginas_sin_novedad >= PAGINAS_SIN_NOVEDAD_PARA_CORTAR:
                print(f"[incremental: {PAGINAS_SIN_NOVEDAD_PARA_CORTAR} paginas sin novedad, corto]", end="")
                break

        time.sleep(SLEEP_BETWEEN_REQUESTS)

    _ = con.execute("UPDATE editoriales SET checked = 1, checked_at = CURRENT_TIMESTAMP WHERE url = ?", [url])
    con.commit()
    print()

con.close()
