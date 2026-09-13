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
    res = con.execute(f"SELECT id_lector FROM lectores WHERE checked = 0")

    rows = [row[0] for row in res.fetchall()]
    if len(rows) == 0:
        break

    id_lector = rows[random.randint(0, len(rows)-1)]
    print("update lectores", id_lector, len(rows))

    res = requests.get(f"https://quelibroleo.com/usuarios/{id_lector}", headers=headers, timeout=10)
    tree = lxml.html.fromstring(res.text)

    try:
        nombre = tree.xpath("//div[@class='info']/h4/span/text()")[0].strip()
    except:
        nombre = ""
    try:
        genero = tree.xpath("//div[@class='info']/div[1]/span[1]/text()")[0].strip()
    except:
        genero = ""
    try:
        vive_en = tree.xpath("//div[@class='info']/div[1]/span[2]//text()")[1].replace("\t", "").replace("Vive en ", "").strip()
    except:
        vive_en = ""
    try:
        nacimiento = tree.xpath("//div[@class='info']/div[1]/span[3]//text()")[1].split(" - ")[1].strip()
    except:
        nacimiento = ""
    try:
        cant_puntuaciones = tree.xpath("//div[@class='info']/div[2]/span[1]//text()")[1].replace(' libros', '')
    except:
        cant_puntuaciones = 0
    try:
        url_puntuaciones = tree.xpath("//div[@class='content']//ul/li[2]/a")[0].attrib["href"]
    except:
        url_puntuaciones = ""

    try:
        cant_criticas = tree.xpath("//div[@class='info']/div[2]/span[2]//text()")[1].replace(' libros', '')
    except:
        cant_criticas = 0

    try:
        url_criticas = tree.xpath("//div[@class='content']//ul/li[3]/a")[0].attrib["href"]
    except:
        url_criticas = ""

    _ = con.execute("""
                    UPDATE lectores
                    SET nombre = ?, genero = ?, vive_en = ?, nacimiento = ?, cant_puntuaciones = ?, url_puntuaciones = ?, cant_criticas = ?, url_criticas = ?, checked = 1, checked_at = CURRENT_TIMESTAMP
                    WHERE id_lector = ?""", [nombre, genero, vive_en, nacimiento, cant_puntuaciones, url_puntuaciones, cant_criticas, url_criticas, id_lector])
    con.commit()
    time.sleep(SLEEP_BETWEEN_REQUESTS)
con.close()
