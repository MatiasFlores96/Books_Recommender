import requests
import lxml.html

import sqlite3
import time

SLEEP_BETWEEN_REQUESTS = 0.5

con = sqlite3.connect("data.db")
cur = con.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS editoriales (
    url TEXT PRIMARY KEY,
    checked INTEGER DEFAULT 0,
    checked_at TIMESTAMP
)
""")
con.commit()

letras = ("A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z","0..9")

headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36"}

for letra in letras:
    for page in range(1, 20):
        url = f"https://quelibroleo.com/editoriales?sort={letra.lower()}&page={page}"
        res = requests.get(url, headers=headers, timeout=10)
        tree = lxml.html.fromstring(res.text)
        ahrefs = tree.xpath("//table//a/@href")

        for ahref in ahrefs:
            _ = con.execute("INSERT OR IGNORE INTO editoriales(url, checked) VALUES (?, 0)", [ahref])
            #print(ahref)
        con.commit()

        print(letra, page, len(ahrefs))

        if len(ahrefs) < 50:
            break

        time.sleep(SLEEP_BETWEEN_REQUESTS)

con.close()
