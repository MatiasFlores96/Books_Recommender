import requests
import lxml.html

import sqlite3
import random
import time

headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36"}

SLEEP_BETWEEN_REQUESTS = 0.3

con = sqlite3.connect("data.db")
cur = con.cursor()

while True:
    res = con.execute(f"SELECT id_lector, url_puntuaciones, cant_puntuaciones FROM lectores WHERE checked = 1")

    rows = [(row[0], row[1], row[2]) for row in res.fetchall()]
    if len(rows) == 0:
        break

    id_lector, url_puntuaciones, cant_puntuaciones = rows[random.randint(0, len(rows)-1)]
    print("update interacciones", id_lector, len(rows), end="", flush=True)

    if not url_puntuaciones:
        print(" (sin url_puntuaciones, nada que hacer)")
        _ = con.execute("UPDATE lectores SET checked = 2, checked_at = CURRENT_TIMESTAMP WHERE id_lector = ?", [id_lector])
        con.commit()
        continue

    for p in range(1, 10000):
        print(".", end="", flush=True)

        res2 = con.execute(f"SELECT count(*) AS cant FROM interacciones WHERE id_lector = ?", [id_lector])
        cant_interacciones = res2.fetchone()[0]

        if cant_interacciones >= cant_puntuaciones:
            break

        if p > 1:
            res = requests.get(url_puntuaciones + f"?sort=&page={p}", headers=headers, timeout=20)
        else:
            res = requests.get(url_puntuaciones, headers=headers, timeout=10)

        tree = lxml.html.fromstring(res.text)

        ratings = [e.attrib['data-rating'] for e in tree.xpath("//div[@id='rating']")]
        id_libros = [e.attrib['href'].replace('https://quelibroleo.com/', '') for e in tree.xpath("//div[@class='item']//div[@class='row']/div[1]/a")]
        fechas = [e.text_content().strip()[-10:] for e in tree.xpath("//div[@class='extra_info']//small")]

        for rating, id_libro, fecha in zip(ratings, id_libros, fechas):
            # sin esto, un libro nunca visto por 00/01 (ej. de una editorial
            # no indexada) quedaba huerfano: referenciado en interacciones
            # pero sin fila propia en libros (ver resultados.md, 2026-09-07).
            _ = con.execute("INSERT OR IGNORE INTO libros(id_libro, checked) VALUES (?, 0)", [id_libro])
            _ = con.execute("INSERT OR IGNORE INTO interacciones(id_lector, id_libro, fecha, rating) VALUES (?, ?, ?, ?);", [id_lector, id_libro, fecha, rating])
        con.commit()


        if len(ratings) < 10:
            break

        time.sleep(SLEEP_BETWEEN_REQUESTS)

    print()
    _ = con.execute("UPDATE lectores SET checked = 2, checked_at = CURRENT_TIMESTAMP WHERE id_lector = ?", [id_lector])
    con.commit()
con.close()
