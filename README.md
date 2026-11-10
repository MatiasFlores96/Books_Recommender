# Sistema de recomendación de libros — Tesis de Maestría en Ciencia de Datos

Comparación de sistemas de recomendación sobre un dataset propio en español,
scrapeado de quelibroleo.com (48.943 libros con metadata, 11.345 lectores,
~482.000 valoraciones y ~105.000 críticas de texto).

El hallazgo central es que **ALS y el modelo Two-Tower son complementarios
de forma medible**: se reparten el catálogo según cuánta evidencia
colaborativa tiene cada libro. El híbrido conmutado (`router` en el código),
que ordena con el Two-Tower los libros sin interacciones y promedia los
percentiles de los dos en el resto, supera a ambos.

## Cómo leer este repositorio

- **Los números de la tesis** salen de los CSV de `resultados/` (versión 10,
  del 2026-11-09). El mapa de abajo dice qué experimento y qué archivo
  producen cada tabla y cada figura.
- **Las tablas ya armadas** de las secciones 4.4 a 4.11 y de los anexos están
  en `informes/tablas_capitulo_4.md` e `informes/tablas_anexos.md`.
- **[resultados.md](resultados.md)** es la bitácora del trabajo, en orden
  cronológico. Cada entrada tiene los números de su momento; los finales son
  los de la última re-corrida (v10).
- **Para correr algo:** «Instalación» y «Reproducir los resultados», más
  abajo.

### Estructura

| Carpeta | Contenido |
|---|---|
| `scraping/` | Los 6 scripts de scraping, en orden de ejecución (`00`→`05`) |
| `src/data/` | Limpieza, splits temporales y seudonimización |
| `src/models/` | Los 17 modelos, todos bajo la interfaz común de `base.py` |
| `src/evaluation/` | Evaluador y métricas — **una sola implementación para todos** |
| `src/config_final.py` | Fuente única de verdad de la configuración final |
| `experimentos/` | Scripts que regeneran cada tabla de la tesis |
| `resultados/` | El CSV que escribe cada experimento; en `historico/`, los que reemplazó cada versión (lo explica su `LEEME.md`) |
| `informes/` | Las tablas de la tesis que arman los experimentos 32 y 34 (`tablas_capitulo_4.md`, `tablas_anexos.md`); `figuras/` (SVG de `16_graficos.py` y PNG de `tesis/rasterizar.py`); `referencias_tesis.md` (registro de referencias y de la numeración de tablas y figuras) y `ficha_modelos.md` (ficha de los 17 modelos) |
| `tesis/` | `borrador.md` (borrador en markdown, con los números previos a la re-corrida v10; la versión vigente es el documento de Word) y los scripts que lo pasan a Word y a Google Docs |
| `tests/` | Regresión de los invariantes que costaron bugs reales |
| `configs/` | Configuraciones para correr un modelo suelto con `src/experiment.py` |
| `notebooks/` | EDA y análisis exploratorios iniciales |
| `resultados.md` | Bitácora cronológica completa de hallazgos |

### De la tesis al código

Cada número sale de un CSV de `resultados/`, que escribe un script de
`experimentos/` (se los nombra por su número: `01` es `01_tabla_maestra.py`).
Las tablas 4.5 a 4.16 y las de los anexos además se arman en markdown con `32`
y `34`; las figuras las dibuja `16` y `tesis/rasterizar.py` las pasa a PNG.

| En la tesis | Experimentos | Archivos en `resultados/` |
|---|---|---|
| Tablas 3.1 a 3.3 y Figura 3.1 (datos y particiones) | `27` | `estadisticas_dataset.csv`, `distribuciones_dataset.csv` |
| Figura 3.2 (arquitectura del Two-Tower) | `25` | — (escribe directo en `informes/figuras/`) |
| Tabla 3.5 (umbral y peso del híbrido) | `11` | `umbral_router.csv` |
| Tabla 3.6 (híbrido ponderado) | `26` | `mezcla_lineal_cf_cb.csv` |
| Tablas 3.7 y 3.8 (resumen del ajuste y de las pruebas) | los de los Anexos A y B | ver esas filas |
| Tablas 4.1 y 4.2 (los 17 modelos en test) | `01`, `09` | `tabla_maestra.csv`, `metricas_completas_sampleado.csv` |
| Figura 4.1 (acierto en libros sin y con historial) | `09` | `metricas_completas_sampleado.csv` |
| Tabla 4.3 (validación) | `01 --split validation`, `28` | `tabla_maestra_validation.csv`, `validacion_por_lector.csv` |
| Tabla 4.4 (Two-Tower contra ALS, diez semillas) | `02` | `multiseed_v5_comun.csv` |
| Tabla 4.5 y Figura 4.2 (curva de cruce) | `15`, `30` | `curva_de_cruce.csv`, `perfil_segmentos.csv` |
| Tabla 4.6 (lectores según su historial) | `13` | `cold_start_lector.csv` |
| Tablas 4.7 y 4.8 (críticas) | `05`, `19`, `30` | `features_nuevas.csv`, `sentimiento_escalar.csv`, `perfil_segmentos.csv` |
| Tabla 4.9 (ablación del Two-Tower) | `29` | `ablacion_two_tower_resumen.csv` |
| Tabla 4.10 (autor) | `33` | `autor_por_segmento.csv` |
| Tabla 4.11 (ALS, Two-Tower y sus combinaciones) | `10` | `router_pareado_sampleado.csv` |
| Tablas 4.12 y 4.14 y Figura 4.3 (catálogo completo) | `09`, `01` | `metricas_completas_full.csv`, `tabla_maestra.csv` |
| Tabla 4.13 (los mejores en catálogo completo) | `31` | `catalogo_completo_por_modelo.csv`, `catalogo_completo_pareado.csv` |
| Tabla 4.15 (ventana 2024) | `12` | `robustez_temporal.csv` |
| Tabla 4.16 (costo computacional) | `14` | `costo_computacional.csv` |
| Tabla A.1 (configuración final) | `34` | — (sale de `src/config_final.py`) |
| Tablas A.2 y A.3 (ajuste de los modelos de referencia) | `03`, `20`, `38` | `tuning_*.csv`, `revision_modelos_*.csv` |
| Tablas B.1 a B.5 (pruebas del Two-Tower) | `03`, `05` a `08`, `18` a `20`, `40`, `42` | `tuning_two_tower*.csv`, `revalidacion_negativos.csv`, `features_nuevas.csv` y los demás que lee `34` |
| Tabla B.6 (calibración) | `04` | `calibracion_ranking.csv` |

Las Tablas 3.4, 3.9 y 3.10 (modelos, métricas y bibliotecas) son descriptivas.
`informes/referencias_tesis.md` registra la numeración de todas las tablas y
figuras.

### Nombres en el código y en la tesis

El código y los CSV conservan nombres de antes de la redacción:

| En la tesis | En el código | En los CSV |
|---|---|---|
| ALS | `cf_classic` | "CF clasico", "CF" o "ALS" |
| Híbrido conmutado | `router` | "ROUTER" o "Híbrido conmutado" |
| *Content-based* (resumen, autor, editorial y género) | `content_based` | "Content-based"; en `tabla_maestra.csv`, "Content-based (resumen)", nombre que quedó de la versión de solo resumen |
| Two-Tower y Neural CF, de *ranking* y de regresión | `two_tower`, `two_tower_regression`, `neural_cf_ranking`, `neural_cf_regression` | "(ranking)" y "(regresion)", o "(rank)" y "(reg)" |
| Libros sin historial y con historial | `cold`, `warm` | sufijos `_cold` y `_warm` (*hit* frío y cálido) |

La ficha de los 17 modelos (familia, qué optimiza, qué información usa) está en
`informes/ficha_modelos.md`.

## Instalación

```bash
conda env create -f environment.yml
conda activate bookrec-thesis
```

Keras corre sobre torch: `environment.yml` define `KERAS_BACKEND=torch` al
activar el entorno (fuera de conda, hay que definir esa variable antes de
correr cualquier script). Las versiones fijadas son las que produjeron los
resultados.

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
| `01_tabla_maestra.py` | tabla principal, 17 modelos × 5 semillas (`--split validation --seeds 3`: la de validación) |
| `02_h1_multiseed.py` | Two-Tower contra ALS con 10 semillas y Wilcoxon por lector (Tabla 4.4) |
| `03_tuning.py` | barrido de hiperparámetros de todos los modelos (validación) |
| `04_calibracion.py` | demuestra que el RMSE de los modelos de ranking es escala |
| `05_features_nuevas.py` | editorial, críticas por polaridad, perfil de lector |
| `06_hiperparametros_nunca_tuneados.py` | auditoría de los 8 ejes nunca barridos del Two-Tower |
| `07_revalidacion_negativos.py` | ablación de torres + híbrido lineal |
| `08_objetivo_controlado.py` | atribución objetivo vs arquitectura |
| `09_metricas_completas.py` | las dos tablas de métricas (sampleado y catálogo completo) |
| `10_router_pareado.py` | significancia del híbrido contra sus componentes y contra sus dos controles (fusión y conmutación pura) |
| `11_umbral_router.py` | grilla umbral × peso de ALS del híbrido (validación) |
| `12_robustez_temporal.py` | réplica en la ventana 2024 |
| `13_intervalos_y_segmentos.py` | intervalos por bootstrap + cold-start de lector |
| `14_costo_computacional.py` | entrenamiento, inferencia y memoria |
| `15_curva_de_cruce.py` | hit@10 según el historial del libro (la curva de cruce que motiva el híbrido) |
| `16_graficos.py` | emite los SVG de los gráficos desde los csv (`tesis/rasterizar.py` los pasa a PNG) |
| `18_ventana_de_contexto.py` | resumen truncado a 128 tokens contra 512 (validación) |
| `19_sentimiento_escalar.py` | el sentimiento de las críticas como escalar (validación) |
| `20_revision_de_modelos.py` | re-validación de lo que encontró la revisión de los modelos (validación) |
| `21_comparar_candidata.py` | compara dos versiones de los resultados (por defecto, v7 archivada contra la actual) |
| `22_fusionar_parciales.py` | fusiona las filas corridas con `--modelos` en las tablas completas |
| `25_figura_arquitectura.py` | diagrama de la arquitectura del Two-Tower (Figura 3.2) |
| `26_mezcla_lineal.py` | mezcla lineal de ALS y el content-based (el híbrido ponderado descartado) |
| `27_estadisticas_dataset.py` | estadísticas del dataset y de las particiones, y las distribuciones de la Figura 3.1 |
| `28_validacion_por_lector.py` | NDCG@10 de validación separado en lectores con y sin historial |
| `29_ablacion_two_tower.py` | ablación del Two-Tower sobre la configuración final |
| `30_perfil_segmentos_y_criticas.py` | perfil de los segmentos de historial y cobertura de las críticas |
| `31_catalogo_completo_pareado.py` | catálogo completo: los mejores modelos, de a pares |
| `32_tablas_capitulo_4.py` | genera `informes/tablas_capitulo_4.md` (Tablas 4.5 a 4.16, de las secciones 4.4 a 4.11) desde los csv |
| `33_autor_por_segmento.py` | mecanismo del autor en los libros sin historial |
| `34_tablas_anexos.py` | genera `informes/tablas_anexos.md` (Anexos A y B) desde los csv y la config |
| `35_sensibilidad_relevancia.py` | sensibilidad a la definición de relevancia (solo notas ≥ 7) |
| `36_autor_y_contenido.py` | regla por autor y content-based con atributos |
| `38_ajuste_atributos_content_based.py` | pesos de autor, editorial y género del content-based, por semilla (validación) |
| `39_revision_svd.py` | revisión de la implementación y del ajuste de SVD (validación) |
| `40_mejoras_two_tower.py` | pruebas para mejorar el Two-Tower: ponderación por la nota y perfil de autores (validación) |
| `41_mejoras_hibrido.py` | pruebas para mejorar el híbrido: fusión en los libros con historial (validación) |
| `42_ajuste_peso_nota_y_mixto.py` | forma de la ponderación y grilla umbral × peso del híbrido (validación) |
| `43_catalogo_completo_candidatos.py` | control en catálogo completo de las mejoras adoptadas (validación) |

No hay experimentos 17 ni 37. El 23 y el 24 se retiraron: armaban dos informes
que pasaron a ser los Anexos A y B, del 34. Los que cambian la configuración
final (40 a 43) o dependen de ella dejan su decisión en `resultados.md`.

**Orden.** Casi todos los experimentos son independientes. Las excepciones:
`22` va después de un `01` o un `09` corrido con `--modelos`; `28` lee las
tablas del `01` (test y validación) y `14`, la de test; `35` se controla contra
el `10`, y `36` contra el `10` y el `31`; `31 --actualizar` reusa la corrida
completa anterior del `31`, y `29 --resumen` va después del `29`. Al final van
`16`, `32` y `34`, que leen los CSV, y `tesis/rasterizar.py`. La re-corrida v10
tardó unas 9 h 40 en CPU; el orden y el tiempo de cada paso están en
`resultados.md`, en la entrada del 2026-11-09.

```bash
python -u experimentos/01_tabla_maestra.py
python -m pytest tests/ -v                  # 48 pruebas de invariantes metodológicos
```

Los scripts largos conviene correrlos con `-u` para ver el avance.

**Variantes candidatas.** Una configuración que ganó en validación y todavía no
se adoptó se declara en `VARIANTES` (`src/config_final.py`) y se corre con
`CONFIG_VARIANTE=<nombre>`. `crear_modelo` le aplica sus overrides, incluido el
Two-Tower interno del router, y los scripts escriben en `resultados/<nombre>/`,
sin pisar lo publicado. `--modelos` en `01_tabla_maestra.py` corre solo las
filas que cambian. Hoy hay dos: `previa` (la tabla v7) y `v9_tt_sin_ponderar`
(la configuración anterior a la re-corrida del 2026-11-09). Los resultados que
reemplaza cada versión quedan en `resultados/historico/`.

Con `TT_CACHE_DIR=<carpeta>`, cada entrenamiento del Two-Tower se guarda en
disco y uno idéntico lo reusa (no usarlo al medir tiempos).

Un modelo suelto se corre por configuración. Los `*_final.yaml` toman todo de
`src/config_final.py`; los demás yaml de `configs/runs/` son de pruebas
anteriores.

```bash
python src/experiment.py configs/runs/router_final.yaml
```

### Qué NO es reproducible

El scraping original (`scraping/00`–`05`) depende del sitio en vivo y de su
estructura HTML en 2026; se conserva como documentación del origen de los datos,
no como paso reproducible. Todo lo que viene después parte de `data.db`.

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

6. **Reproducibilidad con la misma semilla.** Cada entrenamiento del
   Two-Tower es reproducible bit a bit: `fit` reinicia el generador global
   de Keras que usa el *dropout* de *cold-start*. Antes de ese reinicio
   (configuraciones hasta la v9), el resultado dependía de los Two-Tower
   entrenados antes en el mismo proceso, con diferencias de ~0.003 de NDCG.
   BPR-MF sí varía entre corridas, porque `implicit` actualiza los factores
   en paralelo. Por eso **los números reportados son medias de varias
   semillas con su desvío**.

Los puntos 2 a 5 corresponden a bugs reales que se detectaron durante el
desarrollo y que **invirtieron conclusiones** antes de corregirse;
`tests/test_invariantes.py` existe para que no vuelvan a pasar inadvertidos.

## Datos personales

El scraping obtuvo datos de lectores reales. `src/data/anonimizar.py`
seudonimiza los identificadores y elimina nombre, ciudad y fecha de
nacimiento. El mapa de reversión no se versiona ni se publica. Es
**seudonimización, no anonimización**: los patrones de valoración pueden
re-identificar a un usuario si se cruzan con otra fuente, por lo que el
dataset crudo no se publica.
