import sqlite3
import requests
import lxml.html
import random
import time

headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36"}

SLEEP_BETWEEN_REQUESTS = 0.3

con = sqlite3.connect("data.db")
cur = con.cursor()

while True:
    res = con.execute(f"SELECT id_libro FROM libros WHERE checked = 0" + " AND id_libro IN (SELECT id_libro FROM interacciones) AND titulo IS NULL")

    rows = [row[0] for row in res.fetchall()]
    if len(rows) == 0:
        break

    id_libro = rows[random.randint(0, len(rows) - 1)]

    print("update libros", id_libro, len(rows), end="")
    for p in range(1, 200):
        url = "https://quelibroleo.com/"+ id_libro + f"?sort=&page={p}"
        res = requests.get(url, headers=headers, timeout=10)
        tree = lxml.html.fromstring(res.text)

        if p == 1:
            try:
                img_src = tree.xpath("//img[@class='imgLibros']")[0].attrib["src"]
            except:
                img_src = ""
            try:
                titulo = tree.xpath("//div[@class='libro_info']//h3/text()")[0].strip()
            except:
                titulo = ""
            try:
                autor = tree.xpath("//div[@class='libro_info']//h3/small/a")[0].text
            except:
                autor = ""
            try:
                genero = tree.xpath("//div[@id='info']//ul/li[1]/a")[0].text
            except:
                genero = ""
            try:
                editorial = tree.xpath("//div[@id='info']//ul/li[2]/a")[0].text
            except:
                editorial = ""
            try:
                anio_edicion = tree.xpath("//div[@id='info']//ul/li[3]/text()")[0]
            except:
                anio_edicion = ""
            try:
                isbn = tree.xpath("//div[@id='info']//ul/li[4]/text()")[0]
            except:
                isbn = ""
            try:
                resumen = tree.xpath("//div[@class='content_libro']/p[2]/text()")[0]
            except:
                resumen = ""

            #print(titulo, autor, genero, editorial, anio_edicion, isbn, resumen, id_libro)
            _ = con.execute("UPDATE libros SET titulo = ?, autor = ?, genero = ?, editorial = ?, anio_edicion = ?, isbn = ?, resumen = ?, img_src = ? WHERE id_libro = ?", [titulo, autor, genero, editorial, anio_edicion, isbn, resumen, img_src, id_libro])
            con.commit()

            _ = con.execute("UPDATE libros SET checked = 1, checked_at = CURRENT_TIMESTAMP WHERE id_libro = ?", [id_libro])
            con.commit()

        criticas_pagina = tree.xpath(
            "//div[contains(concat(' ', normalize-space(@class), ' '), ' critica ')]"
        )
        if not criticas_pagina:
            break

        for c in criticas_pagina:
            print(".", end="", flush=True)
            try:
                id_lector = c.xpath(".//div[@class='user_info']/a/@href")[0]
                id_lector = id_lector.replace("https://quelibroleo.com/usuarios/", "")
            except IndexError:
                continue
            try:
                rating = c.xpath(".//div[@data-rating]/@data-rating")[0]
            except IndexError:
                continue
            try:
                fecha = c.xpath(".//div[@class='content']/b/text()")[0].strip()
            except IndexError:
                fecha = ""

            # registrar lectores nuevos vistos via critica (antes se perdian: nunca
            # entraban a `lectores`, asi que 02/03 nunca los scrapeaban)
            _ = con.execute("INSERT OR IGNORE INTO lectores(id_lector, checked) VALUES (?, 0)", [id_lector])
            _ = con.execute("INSERT OR IGNORE INTO interacciones(id_lector, id_libro, fecha, rating) VALUES (?, ?, ?, ?);", [id_lector, id_libro, fecha, rating])
            con.commit()

        time.sleep(SLEEP_BETWEEN_REQUESTS)
    print()
con.close()
