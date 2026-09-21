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
cadena completa, en orden, partiendo de `data.db` (SQLite con lo scrapeado):

### 1. Datos

```bash
python -m src.data.preprocessing        # limpia y escribe data/processed/
python -m src.data.splitting            # train/test (≤2024 · 2025+) y train_tune/validation (≤2022 · 2023-24)
python -m src.data.splitting --comunes  # filtra los cuatro al PROTOCOLO COMÚN (*_comun.parquet)
python -m src.data.anonimizar           # seudonimiza lectores (Ley 25.326); idempotente
```

`--comunes` no es opcional: **todos los experimentos cargan los `*_comun`**, que
son los splits restringidos a los libros con resumen editorial — el subconjunto
que todos los modelos pueden representar. Sin ese paso no hay nada que correr.
`--comunes --verificar` compara contra los archivos existentes sin escribir.

`anonimizar` reescribe también los splits, así que puede correrse antes o
después de generarlos.

### 2. Embeddings de contenido

Se cachean una sola vez. `resumen` y `criticas` tardan ~45 min y ~1 h 40 en CPU;
los otros dos reusan el caché por crítica y son cuestión de segundos.

```bash
python -m src.models.content_based todos   # las cuatro etapas en orden
```

O una por vez: `resumen`, `criticas`, `polaridad`, `perfil-lector`. Las dos
últimas dependen de que `criticas` haya corrido antes.

### 3. Experimentos

Cada script regenera una tabla del capítulo de resultados y escribe su csv en
`resultados/`. Son independientes entre sí salvo donde se indica.

| Script | Qué produce |
|---|---|
| `01_tabla_maestra.py` | tabla principal, 9 modelos × 5 semillas |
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

```bash
python -u experimentos/01_tabla_maestra.py
python -m pytest tests/ -v                  # 16 invariantes metodológicos
```

Los scripts largos conviene correrlos con `-u` para ver el avance.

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
