"""Lee las tablas de data.db / data_test.db y devuelve DataFrames de pandas.

Esquema confirmado contra data/raw/data.db (2026-09-21):
    libros:        id_libro, titulo, autor, genero, editorial, anio_edicion,
                    isbn, resumen, img_src (+ checked_criticas, checked,
                    checked_at: bookkeeping del scraper)
    lectores:      id_lector, nombre, genero, vive_en, nacimiento,
                    cant_puntuaciones, cant_criticas (+ checked, checked_at,
                    url_puntuaciones, url_criticas: bookkeeping)
    interacciones: id_lector, id_libro, fecha, rating   (PK: id_lector, id_libro)
    criticas:      id_critica, id_libro, id_lector, texto, fecha, rating

data_test.db (holdout 2025):
    interacciones_test: id_lector, id_libro, fecha, rating
"""

import sqlite3
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA_DB = DATA_DIR / "data.db"
DATA_TEST_DB = DATA_DIR / "data_test.db"


def load_libros(db_path: Path = DATA_DB) -> pd.DataFrame:
    with sqlite3.connect(db_path) as con:
        return pd.read_sql("SELECT * FROM libros", con)


def load_lectores(db_path: Path = DATA_DB) -> pd.DataFrame:
    with sqlite3.connect(db_path) as con:
        return pd.read_sql("SELECT * FROM lectores", con)


def load_interacciones(db_path: Path = DATA_DB) -> pd.DataFrame:
    with sqlite3.connect(db_path) as con:
        df = pd.read_sql("SELECT * FROM interacciones", con)
    df["fecha"] = pd.to_datetime(df["fecha"], format="%d-%m-%Y", errors="coerce")
    return df


def load_interacciones_test(db_path: Path = DATA_TEST_DB) -> pd.DataFrame:
    with sqlite3.connect(db_path) as con:
        df = pd.read_sql("SELECT * FROM interacciones_test", con)
    df["fecha"] = pd.to_datetime(df["fecha"], format="%d-%m-%Y", errors="coerce")
    return df


def load_criticas(db_path: Path = DATA_DB) -> pd.DataFrame:
    """Tabla `criticas` (H4), creada por scraping/05_criticas_libros.py.
    `fecha` es texto relativo ("hace 2 meses"), no una fecha absoluta."""
    with sqlite3.connect(db_path) as con:
        return pd.read_sql("SELECT * FROM criticas", con)
