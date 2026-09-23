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

Todo número reportado en la tesis sale de un script de este repositorio. La
cadena completa, en orden, partiendo de `data.db` y `data_test.db` (SQLite con
lo scrapeado; el holdout de test está en el segundo):

### 1. Datos

```bash
python -m src.data.preprocessing        # limpia y escribe data/processed/
python -m src.data.splitting            # train/test (≤2024 · 2025+) y train_tune/validation (≤2022 · 2023-24)
python -m src.data.anonimizar           # seudonimiza lectores (Ley 25.326)
```

`anonimizar` va **antes de los embeddings**: el perfil de lector por críticas
se indexa por `id_lector`, así que un caché armado con los nombres de usuario
originales no coincidiría con los splits seudonimizados (el loader falla si
pasa). Si todo ya está seudonimizado, no hace nada. Si encuentra tablas
mezcladas (por ejemplo, se re-corrió `preprocessing` solo), falla y pide
regenerar la cadena desde el principio.

### 2. Embeddings de contenido

Se cachean una sola vez, en CPU:

```bash
python -m src.models.content_based todos   # las seis etapas en orden
```

| Etapa | Qué genera | Tiempo aprox. |
|---|---|---|
| `resumen` | embedding del resumen editorial por libro (128 tokens) | ~45 min |
| `criticas` | embedding por crítica + agregado por libro, sin fuga | ~1 h 40 |
| `polaridad` | centroides de críticas positivas y negativas por libro | segundos |
| `perfil-lector` | perfil de cada lector a partir de lo que escribió | segundos |
| `resumen-512` | ídem `resumen` con 512 tokens (solo experimento 18) | más que `resumen` |
| `sentimiento` | polaridad de cada crítica y su media por libro (solo experimento 19) | ~1 h 50 |

`polaridad`, `perfil-lector` y `sentimiento` reusan el caché por crítica, así
que van después de `criticas`.

### 3. Protocolo común

```bash
python -m src.data.splitting --comunes  # filtra los cuatro splits al PROTOCOLO COMÚN (*_comun.parquet)
```

No es opcional: **todos los experimentos cargan los `*_comun`**, que son los
splits restringidos a los libros con resumen editorial, el subconjunto que
todos los modelos pueden representar. Va después del paso 2 porque el filtro
es el índice de `embeddings_resumen`. `--comunes --verificar` compara contra
los archivos existentes, columna por columna, sin escribir.

### 4. Experimentos

Cada script regenera una tabla del capítulo de resultados y escribe su csv en
`resultados/`. Son independientes entre sí salvo donde se indica.

| Script | Qué produce |
|---|---|
| `01_tabla_maestra.py` | tabla principal, 16 modelos × 5 semillas (`--split validation --seeds 3`: la de validación) |
| `02_h1_multiseed.py` | H1 con 10 semillas y Wilcoxon por usuario |
| `03_tuning.py` | barrido de hiperparámetros de todos los modelos (validación) |
| `04_calibracion.py` | demuestra que el RMSE de los modelos de ranking es escala |
| `05_features_nuevas.py` | editorial, críticas por polaridad, perfil de lector |
| `06_hiperparametros_nunca_tuneados.py` | auditoría de los 8 ejes nunca barridos del Two-Tower |
| `07_revalidacion_negativos.py` | ablación de torres + híbrido lineal |
| `08_objetivo_controlado.py` | atribución objetivo vs arquitectura |
| `09_metricas_completas.py` | las dos tablas de métricas (sampleado y catálogo completo) |
| `10_router_pareado.py` | significancia del router contra sus componentes |
| `11_umbral_router.py` | barrido del umbral de conmutación |
| `12_robustez_temporal.py` | réplica en la ventana 2024 |
| `13_intervalos_y_segmentos.py` | intervalos por bootstrap + cold-start de lector |
| `14_costo_computacional.py` | entrenamiento, inferencia y memoria |
| `15_curva_de_cruce.py` | hit@10 por temperatura del ítem (motiva el router) |
| `16_graficos.py` | emite los SVG de los gráficos desde los csv |
| `18_ventana_de_contexto.py` | resumen truncado a 128 tokens contra 512 (validación) |
| `19_sentimiento_escalar.py` | el sentimiento de las críticas como escalar (validación) |
| `20_revision_de_modelos.py` | re-validación de lo que encontró la revisión de los modelos (validación) |
| `21_comparar_candidata.py` | compara dos versiones de los resultados (por defecto, v7 archivada contra la actual) |
| `22_fusionar_parciales.py` | fusiona las filas corridas con `--modelos` en las tablas completas |
| `23_compilar_pruebas_two_tower.py` | genera `informes/pruebas_two_tower.md` con todas las pruebas del modelo propuesto |
| `24_compilar_tuning_baselines.py` | genera `informes/tuning_baselines.md` con el tuning de todas las baselines |

```bash
python -u experimentos/01_tabla_maestra.py
python -m pytest tests/ -v                  # 45 invariantes metodológicos
```

Los scripts largos conviene correrlos con `-u` para ver el avance.

**Variantes candidatas.** Una configuración que ganó en validación y todavía no
se adoptó se declara en `VARIANTES` (`src/config_final.py`) y se corre con
`CONFIG_VARIANTE=<nombre>`. `crear_modelo` le aplica sus overrides, incluido el
Two-Tower interno del router, y los scripts escriben en `resultados/<nombre>/`,
sin pisar lo publicado. `--modelos` en `01_tabla_maestra.py` corre solo las
filas que cambian.

Un modelo suelto se corre por configuración:

```bash
python src/experiment.py configs/runs/router_final.yaml
```

### Qué NO es reproducible

El scraping original (`scraping/00`–`05`) depende del sitio en vivo y de su
estructura HTML en 2026; se conserva como documentación del origen de los datos,
no como paso reproducible. Todo lo que viene después parte de `data.db`.

## Estructura

| Carpeta | Contenido |
|---|---|
| `scraping/` | Los 6 scripts de scraping, en orden de ejecución (`00`→`05`) |
| `src/data/` | Limpieza, splits temporales y seudonimización |
| `src/models/` | Los 16 modelos, todos bajo la interfaz común de `base.py` |
| `src/evaluation/` | Evaluador y métricas — **una sola implementación para todos** |
| `src/config_final.py` | Fuente única de verdad de la configuración final |
| `experimentos/` | Scripts que regeneran cada tabla de la tesis |
| `tests/` | Regresión de los invariantes que costaron bugs reales |
| `resultados.md` | Bitácora cronológica completa de hallazgos |
| `informes/` | `tablas_y_graficos.md` (tablas finales, se edita a mano) y `figuras/` (SVG que genera `16_graficos.py`) |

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
