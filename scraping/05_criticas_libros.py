"""
05_criticas_libros.py

Scrapea el texto de las criticas de lectores por libro (seccion #comentarios de
https://quelibroleo.com/{id_libro}).

Reutiliza el mismo patron de paginacion que 04_update_libros.py (que ya recorre esta
seccion para backfillear `interacciones`, pero descarta el texto). Este script agrega
la tabla `criticas` con el texto libre de cada resena.

Requiere una columna de control `checked_criticas` en `libros` (se crea sola si no
existe) para poder cortar y retomar sin re-scrapear libros ya procesados.
"""

import sqlite3
import requests
import lxml.html
import random
import time

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36"
}

SLEEP_BETWEEN_REQUESTS = 1.0  # segundos, para no pegarle fuerte al sitio
MAX_PAGES_PER_BOOK = 200      # mismo limite que usa 04_update_libros.py

con = sqlite3.connect("data.db")
cur = con.cursor()

# --- Setup: columna de control + tabla nueva --------------------------------

cur.execute("PRAGMA table_info(libros)")
cols = [c[1] for c in cur.fetchall()]
if "checked_criticas" not in cols:
    cur.execute("ALTER TABLE libros ADD COLUMN checked_criticas INTEGER DEFAULT 0")
    con.commit()

cur.execute("""
CREATE TABLE IF NOT EXISTS criticas (
    id_critica TEXT PRIMARY KEY,   -- viene de data-critica en el HTML
    id_libro TEXT,
    id_lector TEXT,
    texto TEXT,
    fecha TEXT,
    rating INTEGER,
    FOREIGN KEY (id_libro) REFERENCES libros(id_libro),
    FOREIGN KEY (id_lector) REFERENCES lectores(id_lector)
)
""")
con.commit()

# --- Loop principal -----------------------------------------------------

while True:
    res = con.execute("""
        SELECT id_libro FROM libros
        WHERE checked_criticas = 0
          AND id_libro IN (SELECT id_libro FROM interacciones)
    """)
    rows = [row[0] for row in res.fetchall()]
    if len(rows) == 0:
        break

    id_libro = rows[random.randint(0, len(rows) - 1)]
    print("criticas", id_libro, len(rows), "restantes", end="")

    n_criticas_libro = 0
    for p in range(1, MAX_PAGES_PER_BOOK):
        print(f".{p}.", end="", flush=True)
        url = f"https://quelibroleo.com/{id_libro}?sort=&page={p}#comentarios"

        try:
            res = requests.get(url, headers=HEADERS, timeout=10)
        except requests.RequestException as e:
            print(f" [error de red: {e}, reintentando en 5s]")
            time.sleep(5)
            continue

        tree = lxml.html.fromstring(res.text)

        criticas = tree.xpath(
            "//div[contains(concat(' ', normalize-space(@class), ' '), ' critica ')]"
        )
        if not criticas:
            break

        for c in criticas:
            try:
                id_critica = c.xpath(".//div[contains(@class,'likes')]/@data-critica")[0]
            except IndexError:
                continue  # sin id, no podemos deduplicar -> se salta

            try:
                id_lector = c.xpath(".//div[@class='user_info']/a/@href")[0]
                id_lector = id_lector.replace("https://quelibroleo.com/usuarios/", "")
            except IndexError:
                id_lector = ""

            try:
                texto = c.xpath(".//div[@class='content']/p/text()")[0].strip()
            except IndexError:
                texto = ""

            if not texto:
                continue  # sin texto no nos sirve para H4, no vale la pena guardarlo

            try:
                rating = c.xpath(".//div[@data-rating]/@data-rating")[0]
            except IndexError:
                rating = None

            try:
                fecha = c.xpath(".//div[@class='content']/b/text()")[0].strip()
            except IndexError:
                fecha = ""

            con.execute(
                "INSERT OR IGNORE INTO criticas "
                "(id_critica, id_libro, id_lector, texto, fecha, rating) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [id_critica, id_libro, id_lector, texto, fecha, rating],
            )
            n_criticas_libro += 1

        con.commit()

        if len(criticas) < 10:
            break

        time.sleep(SLEEP_BETWEEN_REQUESTS)

    con.execute("UPDATE libros SET checked_criticas = 1 WHERE id_libro = ?", [id_libro])
    con.commit()
    print(f" -> {n_criticas_libro} criticas con texto")

con.close()
