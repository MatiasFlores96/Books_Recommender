"""Limpieza y filtros sobre las tablas crudas (libros, lectores, interacciones).

Ver notebooks/03_eda.ipynb y resultados.md (entrada 2026-08-31, "EDA formal")
para el detalle de los hallazgos que motivan estas reglas.
"""

from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

# Columnas de bookkeeping interno del scraper (00-05) -- no son features,
# no van a los parquet finales.
BOOKKEEPING_COLS_LIBROS = ["checked_criticas", "checked", "checked_at"]
BOOKKEEPING_COLS_LECTORES = ["checked", "checked_at", "url_puntuaciones", "url_criticas"]

# Mapeo genero crudo (normalizado con strip().lower()) -> categoria limpia.
# Construido a mano a partir de los 66 valores distintos encontrados en el EDA
# (ver resultados.md). Categorias con volumen bajo (<130 libros) se agrupan en
# "Varios" en vez de mantenerlas sueltas -- son ruido de catalogacion, no
# generos con suficiente señal para el modelo.
GENERO_MAPPING = {
    "narrativa": "Narrativa",
    "novela negra, intriga, terror": "Novela negra, intriga y terror",
    "novela negra": "Novela negra, intriga y terror",
    "ensayo": "Ensayo",
    "infantil y juvenil": "Infantil y juvenil",
    "juvenil": "Infantil y juvenil",
    "histórica y aventuras": "Histórica y aventuras",
    "fantástica, ciencia ficción": "Fantástica, ciencia ficción",
    "romántica, erótica": "Romántica, erótica",
    "ficción literaria": "Ficción literaria",
    "literatura contemporánea": "Literatura contemporánea",
    "cómics, novela gráfica": "Cómics, novela gráfica",
    "biografías, memorias": "Biografías, memorias",
    "biografiás, memorias": "Biografías, memorias",
    "lecturas complementarias": "Lecturas complementarias",
    "poesía, teatro": "Poesía, teatro",
    "poesía": "Poesía, teatro",
    "no ficción": "No ficción",
    "clásicos de la literatura": "Clásicos de la literatura",
    "clasicos de la literatura": "Clásicos de la literatura",
    "humor": "Humor",
    "historia": "Historia",
    "historia militar": "Historia",
    "historia del cine": "Historia",
    "autoayuda y espiritualidad": "Autoayuda y espiritualidad",
    # cola larga de nicho -> catch-all
    "varios": "Varios",
    "varios, otros géneros": "Varios",
    "": "Varios",
    "música": "Varios",
    "economía": "Varios",
    "arte": "Varios",
    "deportes y juegos": "Varios",
    "cocina": "Varios",
    "empresa": "Varios",
    "psicología y pedagogía": "Varios",
    "medicina": "Varios",
    "medicina divulgativa": "Varios",
    "economía, empresa, marketing": "Varios",
    "dietética y nutrición": "Varios",
    "filología": "Varios",
    "derecho": "Varios",
    "televisión": "Varios",
    "marketing y publicidad": "Varios",
    "filosofía contemporánea": "Varios",
    "didáctica y metodología": "Varios",
    "fotografía": "Varios",
    "esoterismo y ocultismo": "Varios",
    "idiomas": "Varios",
    "guías de viaje": "Varios",
    "feminismo y mujer": "Varios",
    "películas": "Varios",
    "informática": "Varios",
    "naturaleza y ciencia": "Varios",
    "viajes en bolsillo": "Varios",
    "novela": "Varios",
}


def clean_genero(genero: pd.Series) -> pd.Series:
    """Normaliza y mapea genero crudo a categorias limpias (~18, ver GENERO_MAPPING).

    Valores no vistos en GENERO_MAPPING (ej. si el refresh de datos trae
    categorias nuevas del sitio) quedan como NaN en vez de silenciarse en
    "Varios", para que se noten y se agreguen al mapeo a mano.
    """
    normalizado = genero.str.strip().str.lower()
    return normalizado.map(GENERO_MAPPING)


def clean_libros(libros: pd.DataFrame) -> pd.DataFrame:
    """anio_edicion e isbn vienen declarados numericos en el schema pero tienen
    basura de scraping mezclada: 2 libros con texto en anio_edicion (ej. ' crít'),
    943 con isbn no numerico (mayoria ASIN de Amazon tipo 'B00SIAZ1YO' para
    ebooks sin ISBN real, mas blancos). isbn no se usa como feature en ningun
    modelo del plan, asi que la coercion con perdida es aceptable en ambos casos.

    2.171 libros (2026-09-07, ver resultados.md) tenian `resumen` no nulo
    pero vacio ("" o solo espacios) -- pasaban el chequeo notna() de
    build_universe() como si tuvieran metadata completa, y generaban
    embeddings degenerados (de un string vacio) en content_based.py/
    two_tower.py. Se normalizan explicitamente a NaN aca, junto con el resto
    de los campos de texto por consistencia."""
    libros = libros.copy()
    for col in ["titulo", "autor", "editorial", "resumen"]:
        libros[col] = libros[col].str.strip().replace("", None)
    libros["genero"] = clean_genero(libros["genero"])
    libros["anio_edicion"] = pd.to_numeric(libros["anio_edicion"], errors="coerce")
    libros["isbn"] = pd.to_numeric(libros["isbn"], errors="coerce")
    return libros


def clean_interacciones(interacciones: pd.DataFrame) -> pd.DataFrame:
    """Descarta las filas con fecha no parseable (ver EDA, seccion 4): 1 en el
    EDA, 61 con los datos finales -- fechas relativas del re-scrape ("hace 3
    meses", el sitio las muestra asi para lo reciente) y un texto basura.
    Son el 0,013% de la tabla."""
    return interacciones.dropna(subset=["fecha"]).copy()


def clean_lectores(lectores: pd.DataFrame) -> pd.DataFrame:
    """Strip de texto libre y strings vacios -> NaN (perfiles con extraccion
    fallida durante el scraping quedan como "" en vez de NULL). Descarta las
    columnas de bookkeeping del scraper (checked/checked_at/url_*)."""
    lectores = lectores.copy()
    for col in ["nombre", "genero", "vive_en", "nacimiento"]:
        lectores[col] = lectores[col].str.strip().replace("", None)
    cols_a_dropear = [c for c in BOOKKEEPING_COLS_LECTORES if c in lectores.columns]
    return lectores.drop(columns=cols_a_dropear)


def clean_criticas(criticas: pd.DataFrame) -> pd.DataFrame:
    """`fecha` queda como texto relativo tal cual lo devuelve el sitio (ej.
    "hace 2 meses") -- no es parseable a fecha absoluta, ver plan seccion 1."""
    criticas = criticas.copy()
    criticas["texto"] = criticas["texto"].str.strip()
    return criticas


def build_universe(libros: pd.DataFrame, interacciones: pd.DataFrame) -> pd.DataFrame:
    """Libros con metadata completa Y al menos una interaccion -- la poblacion
    real sobre la que se entrena/evalua (48.868 libros con los datos actuales;
    el plan, seccion 1, estimaba ~48.067).

    `interacciones` es la tabla COMPLETA, incluidas las filas posteriores a 2024
    que el split excluye de train y test: los libros del universo sin historia
    en train son los que se leyeron despues del corte (ver el docstring de
    splitting.py y resultados.md, 2026-09-09, hallazgo 4)."""
    con_metadata = libros["resumen"].notna()
    con_interacciones = libros["id_libro"].isin(interacciones["id_libro"])
    return libros[con_metadata & con_interacciones].copy()


def main():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.data.loader import (
        load_criticas,
        load_interacciones,
        load_interacciones_test,
        load_lectores,
        load_libros,
    )

    libros_raw = load_libros()
    nulos_antes = libros_raw["genero"].isna().sum()

    libros = clean_libros(libros_raw)
    interacciones = clean_interacciones(load_interacciones())
    interacciones_test = clean_interacciones(load_interacciones_test())
    universo = build_universe(libros, interacciones)
    lectores = clean_lectores(load_lectores())
    criticas = clean_criticas(load_criticas())

    sin_mapear = libros["genero"].isna().sum() - nulos_antes
    if sin_mapear > 0:
        print(f"AVISO: {sin_mapear} libros con genero no vacio que no matcheo GENERO_MAPPING")

    libros = libros.drop(columns=[c for c in BOOKKEEPING_COLS_LIBROS if c in libros.columns])
    universo = universo.drop(columns=[c for c in BOOKKEEPING_COLS_LIBROS if c in universo.columns])

    print(f"Libros limpios: {len(libros)}")
    print(f"Interacciones limpias: {len(interacciones)}")
    print(f"Interacciones test limpias: {len(interacciones_test)}")
    print(f"Universo (metadata + interacciones): {len(universo)}")
    print(f"Lectores limpios: {len(lectores)}")
    print(f"Criticas limpias: {len(criticas)}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    libros.to_parquet(PROCESSED_DIR / "libros.parquet", index=False)
    interacciones.to_parquet(PROCESSED_DIR / "interacciones.parquet", index=False)
    interacciones_test.to_parquet(PROCESSED_DIR / "interacciones_test.parquet", index=False)
    universo.to_parquet(PROCESSED_DIR / "universo.parquet", index=False)
    lectores.to_parquet(PROCESSED_DIR / "lectores.parquet", index=False)
    criticas.to_parquet(PROCESSED_DIR / "criticas.parquet", index=False)
    print(f"Guardado en {PROCESSED_DIR}")


if __name__ == "__main__":
    import argparse

    # No tiene opciones: argparse esta para que --help (o una opcion
    # desconocida) corte antes de sobreescribir data/processed/ con los
    # nombres de usuario sin seudonimizar.
    argparse.ArgumentParser(
        description="Limpia data.db y data_test.db y escribe data/processed/ "
        "(sobreescribe; despues van splitting y anonimizar).").parse_args()
    main()
