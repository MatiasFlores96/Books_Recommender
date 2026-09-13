# Sistema de recomendación de libros — Tesis de Maestría en Ciencia de Datos

Comparación de sistemas de recomendación sobre un dataset propio en español,
scrapeado de quelibroleo.com (48.943 libros con metadata, 11.345 lectores,
~482.000 valoraciones y ~105.000 críticas de texto).

El hallazgo central es que **CF clásico y el modelo Two-Tower son
complementarios de forma medible**: se reparten el catálogo según cuánta
evidencia colaborativa tiene cada libro, y un *router* que conmuta entre
ellos supera a ambos. Ver [resultados.md](resultados.md) para la bitácora
completa y la tabla maestra.

## Instalación

```bash
conda env create -f environment.yml
conda activate books-recsys
```

## Reproducir los resultados

El pipeline de datos parte de `data.db` (SQLite con lo scrapeado):

```bash
python -m src.data.preprocessing    # limpia y escribe data/processed/
python -m src.data.splitting        # splits temporales
python -m src.data.anonimizar       # seudonimiza lectores (Ley 25.326)
```

Los embeddings de contenido se cachean una sola vez (~45 min cada uno en CPU):

```bash
python -c "from src.models.content_based import build_embeddings_cache; build_embeddings_cache()"
python -c "from src.models.content_based import build_criticas_embeddings_cache; build_criticas_embeddings_cache()"
```

Después, cada script de `experimentos/` regenera una tabla de la tesis:

```bash
python experimentos/01_tabla_maestra.py     # tabla maestra (todos los modelos)
python -m pytest tests/ -v                  # invariantes metodológicos
```

Un modelo suelto se corre por configuración:

```bash
python src/experiment.py configs/runs/router_final.yaml
```

## Estructura

| Carpeta | Contenido |
|---|---|
| `scraping/` | Los 6 scripts de scraping, en orden de ejecución (`00`→`05`) |
| `src/data/` | Limpieza, splits temporales y seudonimización |
| `src/models/` | Los 9 modelos, todos bajo la interfaz común de `base.py` |
| `src/evaluation/` | Evaluador y métricas — **una sola implementación para todos** |
| `src/config_final.py` | Fuente única de verdad de la configuración final |
| `experimentos/` | Scripts que regeneran cada tabla de la tesis |
| `tests/` | Regresión de los invariantes que costaron bugs reales |
| `resultados.md` | Bitácora cronológica completa de hallazgos |

## Decisiones metodológicas que conviene conocer antes de tocar el código

1. **Protocolo temporal estricto.** `train` ≤2024, `test` 2025+ (holdout
   congelado, usado **una sola vez**). Los hiperparámetros se eligen con
   `train_tune` (≤2022) / `validation` (2023-24), nunca con test.

2. **Protocolo común.** Todos los modelos entrenan y se evalúan sobre el
   subconjunto de libros con `resumen` (archivos `*_comun.parquet`), que es
   el universo que *todos* pueden representar. Sin esto, los modelos
   colaborativos accedían a interacciones sobre libros que el Two-Tower ni
   siquiera puede codificar.

3. **El evaluador baraja los candidatos.** Sin ese shuffle, los positivos
   quedaban siempre primero entre los ítems que un modelo no puede puntuar,
   lo que inflaba las métricas de todos los modelos colaborativos.

4. **"Sin señal" rankea último, no en el medio.** Un ítem que un modelo no
   puede puntuar va al fondo; asignarle el promedio global lo hacía ganarle
   a ítems legítimamente mal puntuados.

5. **Los embeddings de críticas se filtran por split.** Las críticas se
   scrapearon en 2026 y cubren todo el período: sin filtrar, la reseña del
   propio usuario de test terminaba dentro del vector del libro que después
   se le recomienda. Es una fuga temporal que aplica a cualquier sistema que
   use contenido generado por usuarios.

Los cuatro últimos puntos corresponden a bugs reales que se detectaron
durante el desarrollo y que **invirtieron conclusiones** antes de
corregirse; `tests/test_invariantes.py` existe para que no vuelvan a pasar
inadvertidos.

6. **Los modelos Keras no son exactamente reproducibles corrida a corrida.**
   La semilla deja la inicialización de pesos determinista, pero el
   entrenamiento no: torch sobre CPU usa varios hilos y las reducciones en
   paralelo suman floats en orden variable. Dos fits con el mismo seed
   difieren en ~0.003 de NDCG — la mitad de la varianza entre seeds
   (±0.0055). Por eso **todos los números reportados son medias de varios
   seeds con su desvío**, y un valor de un solo seed no debe citarse como si
   fuera exactamente reproducible.

## Datos personales

El scraping obtuvo datos de lectores reales. `src/data/anonimizar.py`
seudonimiza los identificadores y elimina nombre, ciudad y fecha de
nacimiento. El mapa de reversión no se versiona ni se publica. Es
**seudonimización, no anonimización**: los patrones de valoración pueden
re-identificar a un usuario si se cruzan con otra fuente, por lo que el
dataset crudo no se publica.
