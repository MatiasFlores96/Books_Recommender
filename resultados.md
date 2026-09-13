# Resultados — Tesis RecSys sobre quelibroleo.com

*Bitácora de hallazgos a medida que se van generando. Referencias cruzadas al
plan en [tesis_recsys_planificacion.md](tesis_recsys_planificacion.md).*

---

## 2026-08-31 — Scraping completo de críticas de texto (H4)

**Qué se hizo:** corrida completa de [05_criticas_libros.py](05_criticas_libros.py)
sobre los 48.067 libros con interacciones (duración ~22h). Antes de correrlo se
detectaron y corrigieron dos bugs de xpath que hacían que el script no
extrajera nada (nunca se había ejecutado contra el sitio real):
- `@class='critica'` no matcheaba porque el HTML real trae `class="critica "`
  (con espacio final) — se cambió a un match por token de clase.
- El xpath del rating apuntaba al `div` contenedor en vez del `div` con el
  atributo `data-rating`.

**Resultado:**

| Métrica | Valor |
|---|---|
| Libros procesados | 48.067 |
| Críticas de texto obtenidas | 103.792 |
| Libros con al menos 1 crítica | 24.541 (51.1%) |
| Críticas con rating asociado | 101.248 (97.5%) |

**Pendiente:** correr refresh de 00→04 (datos nuevos desde julio 2026) y un
segundo pase corto de 05 para el delta, antes de congelar el dataset final.

---

## 2026-08-31 — Validación de consistencia sentimiento↔rating (H4, Paso 2 del plan)

**Qué se hizo:** análisis de sentimiento con `pysentimiento`
(`robertuito-sentiment-analysis`, es) sobre una muestra aleatoria de 5.000
críticas con rating y texto ≥10 caracteres (seed 42). Script:
[notebooks/validacion_criticas_h4.py](notebooks/validacion_criticas_h4.py).
Datos: [notebooks/criticas_sentimiento_sample.csv](notebooks/criticas_sentimiento_sample.csv).

**Resultado:**

| Métrica | Valor |
|---|---|
| Correlación Pearson (score sentimiento vs rating) | 0.564 |
| Correlación Spearman | 0.507 |

| Sentimiento (label) | Rating promedio | Desvío | N |
|---|---|---|---|
| NEG | 5.64 | 2.38 | 1.288 |
| NEU | 7.04 | 1.86 | 428 |
| POS | 8.15 | 1.43 | 3.284 |

Distribución de labels: 65.7% POS, 25.8% NEG, 8.6% NEU (consistente con el
sesgo hacia ratings positivos ya observado en el EDA del dataset completo).

**Interpretación:** correlación moderada — ni floja (el texto tiene calidad y
relación real con el rating) ni tan fuerte como para ser redundante con él
(deja margen para aportar matiz semántico adicional). El orden monótono
NEG < NEU < POS en el rating promedio valida además que el modelo de
sentimiento y el texto scrapeado son consistentes entre sí.

**Conclusión:** resultado favorable para H4 — justifica seguir adelante con
las críticas de texto como fuente de contenido en el ablation del Two-Tower
(sección 6.3 del plan), sin necesidad de replantear la hipótesis.

---

## 2026-08-31 — EDA formal (Capítulo 3)

**Qué se hizo:** notebook [notebooks/03_eda.ipynb](notebooks/03_eda.ipynb),
ejecutado de punta a punta sobre `data/raw/data.db` (snapshot 2026-07 +
críticas 2026-08-31).

**Resultado — confirma lo ya documentado en el plan:**

| Métrica | Valor |
|---|---|
| Sparsity matriz usuario-item | 99.9102% |
| Interacciones por libro (mediana / máx) | 2 / 2.231 |
| Interacciones por lector (mediana / máx) | 9 / 2.260 |
| Rating (media / std) | 7.26 / 1.82 |
| Fechas inválidas en `interacciones` | 1 |
| Libros nuevos en test (cold-start) | 2.650 / 9.517 (27.8%) |
| Lectores nuevos en test (cold-start) | 16 / 884 (1.8%) |
| Libros con metadata completa | 50.480 / 128.743 (39.2%) |

**Hallazgo nuevo — `genero` no está tan limpio como decía el plan:** dentro
del subset con metadata completa no hay nulos, pero hay **66 valores
distintos** por inconsistencias de mayúsculas/minúsculas y variantes de
redacción (ej. "Histórica y aventuras" / "HIstórica Y Aventuras"). Normalizar
con `strip().lower()` solo baja a 55 — quedan categorías genuinamente a
distinto nivel de granularidad (ej. "Novela negra, intriga, terror" vs
"Novela negra"). Para llegar a las ~15 categorías limpias que asume el plan
hace falta una tabla de mapeo explícita en `preprocessing.py`, no alcanza con
normalizar texto. **Pendiente:** armar esa tabla de mapeo antes de usar
`genero` como feature.

**Conclusión:** el resto de las estadísticas del plan quedan validadas contra
el dataset real sin sorpresas. El único ajuste necesario es tratar la
limpieza de `genero` como una tarea explícita (mapeo manual/semi-manual) en
vez de asumir que ya viene limpio.

---

## 2026-08-31 — preprocessing.py

**Qué se hizo:** implementado [src/data/preprocessing.py](src/data/preprocessing.py):
`clean_libros`, `clean_interacciones`, `build_universe`, y `GENERO_MAPPING`
(66 valores crudos → 19 categorías limpias, a mano en base al EDA). Corre de
punta a punta y escribe `data/processed/{libros,interacciones,universo}.parquet`.

**Dos bugs de calidad de datos nuevos, encontrados al correrlo (no eran
visibles en el EDA porque esas columnas no se habían tocado):**
- `anio_edicion` (INTEGER en el schema): 2 de 128.743 libros con texto
  scrapeado por error en vez de un año (ej. `' crít'`, `'01-0'`).
- `isbn` (REAL en el schema): 943 de 128.743 con valores no numéricos —
  mayormente ASIN de Amazon (`B00SIAZ1YO`, formato Kindle) para ebooks sin
  ISBN real, más ~515 valores en blanco.

Ambos se resolvieron con `pd.to_numeric(..., errors="coerce")` → NaN. `isbn`
no es feature de ningún modelo del plan, así que la pérdida es irrelevante;
`anio_edicion` sí podría usarse más adelante pero el impacto es 2 filas.

**Resultado:**

| Tabla | Filas |
|---|---|
| `libros` (limpio, sin filtrar) | 128.743 |
| `interacciones` (limpio, 1 fecha inválida descartada) | 461.407 |
| `universo` (metadata completa + al menos 1 interacción) | 48.026 |

`genero` en el universo: 0 nulos, 19 categorías finales (vs. las ~15 que
asumía el plan — quedó un poco más granular a propósito, ver mapeo en el
código).

**Nota:** el universo dio 48.026 libros vs. los 48.067 que menciona el plan
(diferencia de 41, 0.09%) — probablemente el plan se calculó con un criterio
de filtrado ligeramente distinto. No parece relevante para ninguna decisión
de diseño, no se investigó más a fondo.

---

## 2026-08-31 — Refresh de datos (00→04) y saneamiento del pipeline de scraping

**Contexto:** `data.db` (de `data.zip`) resultó ser un export "limpio" del
snapshot de julio 2026 — no tenía la tabla `editoriales` ni las columnas
`checked` que `00`-`04` necesitan para funcionar de forma incremental. No
existe otra copia con ese tracking. Se reconstruyó el esquema desde cero:
tabla `editoriales` nueva, columnas `checked`/`checked_at` en `libros` y
`lectores`, columnas `cant_puntuaciones`/`url_puntuaciones`/`cant_criticas`/
`url_criticas` en `lectores` (no existían, son necesarias para que `03`
sepa qué URL pedirle a cada lector). Estado inicial backfillado: 50.523
libros ya completos marcados `checked=1` (no re-procesar), 78.220 pendientes;
los 11.285 lectores quedaron todos `checked=0` — no era opcional, sin
`url_puntuaciones` guardado `03` no puede funcionar para ninguno.

**Bugs reales encontrados y corregidos en el código, ninguno visible hasta
ahora porque estos scripts nunca se habían corrido de punta a punta:**
- `04_update_libros.py` tenía el mismo bug de xpath que ya habíamos
  encontrado y arreglado en `05` (`@class='critica'` no matcheaba el HTML
  real `class="critica "`) — el backfill de interacciones vía críticas de
  `04` nunca funcionó desde que se escribió. Se reescribió con el mismo
  patrón robusto de `05` (extracción por elemento en vez de listas paralelas
  con `zip()`, que era frágil ante campos faltantes).
- `04_update_libros.py`: `rows[random.randint(0, len(rows))]` — el límite
  superior de `randint` es inclusivo, así que podía devolver un índice fuera
  de rango y tirar `IndexError`. Con 78.220 libros pendientes se esperaban
  ~11 crashes en una corrida completa. Corregido a `len(rows) - 1`.
- `03_update_interacciones.py`: cuando un lector no tiene `url_puntuaciones`
  (perfil sin críticas, caso común), el `continue` nunca lo marcaba como
  `checked` → **loop infinito** sobre ese mismo lector en cada vuelta del
  `while True`. Corregido para marcarlo `checked=2` antes de continuar.
- Gap estructural: ningún script descubre lectores completamente nuevos —
  `02`/`03` solo procesan `id_lector` ya presentes en `lectores`. Se parcheó
  `04` para registrar (`INSERT OR IGNORE`) cualquier `id_lector` nuevo visto
  en una crítica, para que quede en cola para `02`/`03` en la próxima
  pasada. `05` tiene el mismo gap (no se tocó, ya había corrido).

**Mejoras de robustez para el futuro:** se agregó `checked_at` (timestamp)
en vez de solo un flag binario en `editoriales`/`libros`/`lectores`, y un
modo incremental opcional en `01` (`MODO_INCREMENTAL`, apagado por defecto)
que corta la paginación de una editorial tras 2 páginas seguidas sin libros
nuevos — pensado para refreshes futuros más baratos, no verificado todavía
contra el orden real de listado del sitio (heurística, documentada como tal
en el código). Se agregó `time.sleep` de cortesía a `00`/`01`/`02`/`03`/`04`
(ninguno lo tenía salvo `05`).

**Validado en vivo antes de lanzar la corrida completa** (xpaths de
metadata de libro, listado de libros por editorial, y perfil de lector) —
los tres funcionan contra el sitio real tal como estaban escritos.

**Decisión de alcance:** Matt eligió el re-walk **completo** de las 4.243
editoriales (no solo las nuevas) para esta corrida, ya que no hay forma
barata de detectar "solo lo nuevo" sin el modo incremental (que queda
armado pero sin validar para la próxima vez).

**Estado:** completado (2026-09-01). `01→02→03→04` corrieron de punta a
punta sin errores tras los fixes. Resultado:

| Tabla | Antes | Después | Δ |
|---|---|---|---|
| `libros` | 128.743 | 136.123 | +7.380 |
| `libros` con metadata completa | 50.523 | 50.892 | +369 |
| `lectores` | 11.285 | 11.320 | +35 |
| `interacciones` | 461.408 | 482.110 | +20.702 |
| `libros` con al menos 1 interacción | 48.137 | 51.092 | +2.955 |

Los +35 lectores nuevos confirman que el fix de `04` (registrar `id_lector`
nuevos vistos en críticas) funcionó — antes se perdían silenciosamente, sin
entrar nunca a `lectores` y por lo tanto sin scrapear su perfil/historial.
Esos 35 quedaron `checked=0`, en cola para una futura pasada de `02`/`03`.

**Pendiente:** correr `05` de nuevo — 2.748 libros tienen interacciones pero
todavía no críticas (`checked_criticas=0`), es el delta real a cubrir; el
diseño incremental de `05` (`WHERE checked_criticas=0`) lo cubre automático
sin tocar los 48.067 ya scrapeados.

**Segundo pase de `05` (2026-09-01):** cubrió los 2.748 libros pendientes.
Críticas totales: 103.792 → **105.401** (+1.609). Libros con al menos 1
crítica: 24.541 → **25.519** (+978).

**`preprocessing.py` extendido:** ahora también limpia y exporta `lectores`
y `criticas` a `data/processed/` (antes solo `libros`/`interacciones`/
`universo`), y dropea las columnas de bookkeeping del scraper
(`checked`/`checked_at`/`url_puntuaciones`/`url_criticas`) de los parquet
finales, que antes se colaban sin querer. Re-corrido contra los datos
refrescados:

| Tabla procesada | Filas |
|---|---|
| `libros` | 136.123 |
| `interacciones` | 482.073 |
| `universo` | 50.772 |
| `lectores` | 11.320 |
| `criticas` | 105.401 |

**Hallazgo — limitación del dataset: `fecha` no siempre refleja cuándo se
leyó el libro, sino cuándo se cargó al sistema.** Se detectó investigando por
qué había interacciones con fecha posterior a 2024 en la tabla de train.
Verificado en vivo (xpath de `03_update_interacciones.py`) que la extracción
de fechas es correcta — no es un bug de scraping. El patrón real:

| Métrica | Valor |
|---|---|
| Interacciones en un grupo de 4+ del mismo lector con fecha idéntica | 295.234 / 482.110 (61,2%) |
| Lectores con al menos un grupo así | 6.284 / 10.724 (58,6%) |
| Mediana de interacciones — lectores afectados vs no afectados | 30 vs 2 |
| Lectores con >100 interacciones (12% de lectores) — % del volumen total que aportan | 66% (318.008 de 482.110) |
| De las interacciones de esos power users, % en un cluster de fecha | 58,8% |

Concentrado casi enteramente en usuarios muy activos (power users), consistente
con el patrón ya visto en el EDA original (long-tail: máximo de 2.260
interacciones por un solo lector). Interpretación: cuando alguien carga de una
sentada su historial de lectura acumulado (común en sitios tipo Goodreads),
todo ese lote queda fechado el día de la carga, no el día real de lectura.

**No es corregible en preprocessing** — no hay forma de recuperar la fecha
real si el sitio nunca la tuvo. Queda documentado como **limitación
metodológica para el Capítulo 6** (discusión): el split temporal
train≤2024/test=2025 separa "cuándo se registró la interacción", no
necesariamente "cuándo ocurrió la lectura", para una fracción mayoritaria
del dataset. No amerita ningún cambio de código.

---

## 2026-09-01 — Bug crítico: `interacciones` ya no es automáticamente "train"

**Contexto:** al actualizar el notebook de EDA (`03_eda.ipynb`) con los datos
consolidados, el cold-start de libros en test colapsó de 27.8% a un
sospechoso **0.1%** (7 de 9.517). Investigando la causa (ligada al hallazgo
de arriba): el refresh del 2026-08-31 volvió a scrapear el historial
completo de cada lector (`02`/`03`), y **20.636 de las 482.110 filas de la
tabla `interacciones` quedaron con fecha 2025 o 2026** — mezcladas en la
misma tabla física que veníamos tratando como "todo es train (≤2024)".

Al filtrar explícitamente `fecha <= 2024-12-31` antes de calcular cualquier
estadística de train, el cold-start vuelve exactamente a **27.8%** (2.650 de
9.517), igual que en el EDA original. El resto de las métricas (sparsity,
rating promedio, long-tail) también coinciden casi exactamente una vez
aplicado el filtro correcto — confirma que el dataset subyacente está bien,
el problema era puramente de cómo se estaba particionando.

**Corregido en `03_eda.ipynb`:** ahora filtra `interacciones` a `fecha<=2024`
inmediatamente después de cargarla, con un comentario explícito explicando
por qué (para que no se repita el error al tocar el notebook más adelante).

**Pendiente para `splitting.py` — decisión de diseño abierta:** ¿qué hacer
con esas 20.636 filas "de más"? `interacciones_test` (el holdout separado,
`data_test.db`) no las tiene — es un archivo congelado que el refresh no
tocó. Dos opciones:
1. **Conservadora (recomendada):** dejar `interacciones_test` como fuente
   única de verdad para test, y simplemente excluir esas 20.636 filas de
   todo (ni train ni test) — evita el riesgo de duplicar información si
   coinciden con filas que ya están en el test congelado, y no compromete
   la reproducibilidad del split ya usado en el EDA original.
2. Pooler todo (`interacciones` + `interacciones_test`) y re-derivar el
   split puramente por fecha — más "correcto" en el papel, pero exige
   deduplicar contra `interacciones_test` y perdemos el ancla de un test
   set congelado y ya validado.

No se implementó ninguna todavía — es la primera decisión a tomar al
escribir `splitting.py`.

---

## 2026-09-06 — `splitting.py` implementado

**Qué se hizo:** [src/data/splitting.py](src/data/splitting.py) — `load_train_universe()`
(excluye fecha>2024, la decisión conservadora de arriba), `primary_split()`
(train≤2024 / test=holdout congelado) y `robustness_split()` (splits de
robustez de la sección 6.3.4, parametrizable). `preprocessing.py` ahora
también limpia y exporta `interacciones_test.parquet` (antes solo se leía
del raw, no se procesaba). `main()` escribe `train.parquet`/`test.parquet`.

**Resultado:**

| | Filas | Rango de fechas |
|---|---|---|
| Train | 461.437 | 2008-02-24 — 2024-12-31 |
| Test | 18.419 | 2025-01-01 — 2026-06-17 |

Cold-start libros en test: 27.8% (2.650/9.517). Cold-start lectores: 1.7%
(15/884). Coincide con el EDA (Cap. 3) una vez aplicado el filtro correcto.

**Hallazgo — otra imprecisión del plan:** `interacciones_test` NO es "100%
del año 2025" como dice la sección 1 del plan. Es un holdout congelado con
**12.977 filas de 2025 y 5.442 de 2026** (hasta 2026-06-17) — probablemente
se construyó tomando "toda la actividad reciente al momento de armar el
holdout" (`data_test.db` está fechado 2026-06-24), no un corte estricto por
año calendario. No invalida el split (train≤2024 / test=holdout sigue siendo
un corte temporal válido, test sigue siendo estrictamente posterior a
train), pero hay que corregir cómo se describe el test set en la tesis:
"holdout congelado ene 2025–jun 2026", no "100% del año 2025".

---

## 2026-09-06 — Circuito completo probado con Popularidad (primer baseline)

**Qué se hizo:** implementados [src/evaluation/metrics.py](src/evaluation/metrics.py)
(RMSE, MAE, NDCG@k con relevancia graduada, Recall@k), [src/models/popularity.py](src/models/popularity.py)
(regresión: promedio por libro; ranking: Bayesian average estilo IMDB),
[src/evaluation/evaluator.py](src/evaluation/evaluator.py) (ranking con
negativos sampleados, 100 por usuario, seed 42 — full-catalog queda para
validación de robustez más adelante) y [src/experiment.py](src/experiment.py)
(orquesta config→data→modelo→eval→MLflow). Corrido de punta a punta contra
`train.parquet`/`test.parquet`/`universo.parquet` reales.

**Ajustes de infraestructura en el camino** (aplican a todos los modelos
futuros, no solo Popularidad):
- `mlflow>=3` deprecó el backend de filesystem plano (`./mlruns`) — se
  cambió a `sqlite:///mlruns/mlflow.db`, sigue sin necesitar servidor.
- Los nombres de métrica de MLflow no aceptan `@` (ej. `ndcg@10`) — se
  sanean a `ndcg_at_10` antes de loguear.

**Resultado — Popularidad (baseline):**

| Métrica | Valor |
|---|---|
| RMSE | 2.2399 |
| MAE | 1.5865 |
| NDCG@10 | 0.3973 |
| Recall@10 | 0.2819 |

**Conclusión:** el circuito completo (config → split → modelo → métricas →
tracking) queda validado con el caso más simple. Sumar CF clásico
(`surprise`+`implicit`), content-based y Neural CF es ahora mecánico — cada
uno solo necesita implementar `BaseRecommender` y un yaml en `configs/runs/`.

**Análisis de los resultados (contra baselines triviales):**

| | RMSE | MAE |
|---|---|---|
| Trivial (siempre promedio global) | 2.3276 | 1.6686 |
| Popularidad (promedio por libro) | 2.2399 | 1.5865 |
| Popularidad con Bayesian shrinkage (probado, no usado) | 2.2793 | 1.6148 |

Mejora modesta (~4% RMSE) sobre el trivial, esperable para un modelo no
personalizado. El shrinkage bayesiano **empeora** la predicción de rating
(la mayoría de las filas de test caen en libros populares con muchas
valoraciones, donde el promedio crudo ya es confiable y el shrinkage
introduce sesgo innecesario) — confirma que la decisión de diseño actual
(promedio crudo para `predict_rating`, Bayesian solo para `rank_topk`) es
correcta.

| | NDCG@10 | Recall@10 |
|---|---|---|
| Ranking aleatorio | 0.1209 | 0.0890 |
| Popularidad | 0.3973 | 0.2819 |

Popularidad es ~3.2-3.3x mejor que el azar — señal real, no ruido del
muestreo de negativos.

**Segmentación cold-start vs warm-start agregada a `evaluator.py`** (H2/H3,
plan sección 6.1) — `evaluate()` ahora acepta `train_libros` y devuelve
`rmse_cold`/`rmse_warm`/`mae_cold`/`mae_warm` y `hitrate@10_cold`/`hitrate@10_warm`
(hit-rate por item en vez de NDCG/Recall, que no se descomponen limpio por
segmento al estar acopladas por el descuento logarítmico de posición).

| | RMSE cold | RMSE warm | Hitrate@10 cold | Hitrate@10 warm |
|---|---|---|---|---|
| Popularidad | 2.4563 | 2.1643 | 0.0000 | 0.2013 |
| CF clásico | 2.3626 | 2.1621 | 0.0024 | 0.2978 |

**Lectura:** ningún baseline puede recomendar nada en cold-start (Popularidad
exactamente 0% — un libro sin interacciones en train recibe el promedio
global vía Bayesian average, igual que cualquier otro cold, nunca compite
con libros bien puntuados; CF 0.24%, indistinguible de 0, es un artefacto de
desempate del ranking entre candidatos con score `-inf`, no señal real). En
warm-start CF le saca 48% de ventaja relativa a Popularidad (0.298 vs 0.201)
— toda la mejora de CF vive ahí. Establece el piso (~0%) que el Two-Tower
necesita superar para validar H2.

## 2026-09-06 — `content_based.py` (embeddings + coseno) y confirmación de H3

**Qué se hizo:** [src/models/content_based.py](src/models/content_based.py) —
embeddings de `resumen` con `sentence-transformers`
(`paraphrase-multilingual-mpnet-base-v2`, 768d, cacheados en
`data/processed/embeddings_resumen.npy`, ~42 min en CPU sobre 50.849
resúmenes, una sola vez). `predict_rating`/`rank_topk`: rating estimado por
similaridad de coseno ponderada contra los libros ya puntuados por el
lector (solo similitudes positivas cuentan). A diferencia de CF/Popularidad,
puede puntuar libros con 0 interacciones en train mientras tengan `resumen`.

**Resultado — comparación completa de baselines hasta ahora:**

| | RMSE | MAE | Hitrate@10 cold | Hitrate@10 warm | NDCG@10 | Recall@10 |
|---|---|---|---|---|---|---|
| Trivial | 2.3276 | 1.6686 | — | — | — | — |
| Random ranking | — | — | — | — | 0.1209 | 0.0890 |
| Popularidad | 2.2399 | 1.5865 | 0.0000 | 0.2013 | 0.3973 | 0.2819 |
| CF clásico | 2.2132 | 1.5413 | 0.0024 | 0.2978 | 0.5654 | 0.4328 |
| Content-based | 2.2516 | 1.5800 | 0.1052 | 0.0617 | 0.1618 | 0.1067 |

**Conclusión — confirma H3 limpio:** content-based es el único de los tres
que aporta algo real en cold-start (10.5% hitrate vs ~0% de los otros dos),
porque es el único que no depende de interacciones en train. En warm-start
es claramente el peor (6.2% vs 20-30%) — pierde precisión donde CF tiene
mucha señal colaborativa. El NDCG@10/Recall@10 agregado (0.16/0.11) queda
cerca del azar porque solo 24.7% del test es cold-start: el mal desempeño en
el 75% warm domina el promedio y esconde la ventaja real en el segmento
chico. Confirma que la segmentación cold/warm de `evaluator.py` no era
opcional — sin ella se concluiría erróneamente que content-based "no sirve".

Deja el terreno preparado para el Two-Tower: la propuesta de H1/H2 es
combinar ambas señales para tener el ~20-30% de CF en warm y el ~10%+ de
content-based en cold, en vez de tener que elegir una.

## 2026-09-06 — `neural_cf.py` (He et al. 2017) y el objetivo de entrenamiento importa más que la arquitectura

**Qué se hizo:** [src/models/neural_cf.py](src/models/neural_cf.py) — GMF +
MLP (Keras 3, backend torch — ver decisión abajo), misma arquitectura
entrenada con dos objetivos vía config (`objetivo: regression|ranking`):
MSE directo sobre el rating, o negative sampling + binary cross-entropy
(el objetivo original del paper NCF).

**Decisión de stack (con Matt):** el plan decía "JAX/Keras" pero en esta
máquina Keras 3 usa backend torch por defecto y `jax` ni está instalado —
sin GPU/TPU no hay razón técnica para jax. Se sigue con Keras 3 + torch
(mismo código, cero setup extra). De paso se corrigió la sección 7 del plan:
el Two-Tower de VG_Recommender real es PyTorch puro, no JAX/Keras como decía.

**Tuning rápido (pedido por Matt tras ver que el RMEE inicial quedaba peor
que Popularidad):** sin regularizar, la variante `regression` sobreajusta
rápido — RMSE empeora de 2.28 a 2.38 entre 5 y 50 épocas (tablas de
embeddings grandes para el volumen de interacciones por entidad). L2 en
embeddings + capas densas: `l2=0.01, epochs=10` fue el mejor punto de un
sweep manual. **Trampa encontrada:** ese mismo `l2` aplicado a la variante
`ranking` la rompió (NDCG cayó de 0.52 a 0.05, peor que el azar) — MSE y BCE
tienen escalas de loss muy distintas, no hay un `l2` compartido razonable.
Se separó: cada objetivo trae su propio `l2`/`epochs` en su yaml.

**Resultado final — todos los baselines juntos:**

| Modelo | Objetivo | RMSE | MAE | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|---|---|---|
| Trivial | — | 2.3276 | 1.6686 | — | — | — | — |
| Random | — | — | — | 0.1209 | 0.0890 | — | — |
| Popularidad | — | 2.2399 | 1.5865 | 0.3973 | 0.2819 | 0.0000 | 0.2013 |
| CF clásico | regresión/ranking | 2.2132 | 1.5413 | 0.5654 | 0.4328 | 0.0024 | 0.2978 |
| Content-based | ambos | 2.2516 | 1.5800 | 0.1618 | 0.1067 | 0.1052 | 0.0617 |
| Neural CF | regresión (tuneado) | 2.2456 | 1.5729 | 0.4216 | 0.3052 | 0.0024 | 0.2117 |
| Neural CF | ranking | (logit, no comparable) | | 0.5105 | 0.4056 | 0.0024 | 0.2688 |

**Conclusión — responde la pregunta del plan (sección 6.1):** la MISMA
arquitectura (Neural CF), solo cambiando el objetivo de entrenamiento, pasa
de NDCG@10=0.30 (regresión, antes del tuning correcto) a 0.51 (ranking) —
el objetivo de entrenamiento importa más que la arquitectura, al menos en
esta comparación. Ningún modelo puramente colaborativo (CF clásico, Neural
CF) supera ~0.24% de hit-rate en cold-start — confirma que el piso a batir
por el Two-Tower sigue en ~0%, y que solo content-based (10.5%) tiene algo
de señal ahí. Con esto los 4 baselines del plan (Popularidad, CF, Content-
based, Neural CF) están completos — sigue el Two-Tower.

## 2026-09-06 — `two_tower.py`, primera corrida de referencia

**Qué se hizo:** [src/models/two_tower.py](src/models/two_tower.py) — arquitectura
adaptada de VG_Recommender (`25_two_tower_search.py`, PyTorch), portada a
Keras 3 backend torch. Torre de item = ID embedding + MLP sobre embedding de
contenido (`resumen`, reusa el cache de `content_based.py`), con `cs_drop`
(cold-start dropout: durante entrenamiento pone en cero el ID embedding con
cierta probabilidad, forzando a apoyarse en contenido — idea tomada tal
cual de VG_Recommender). Un libro nunca visto en train se puntúa vía
`get_cold_start_emb` (mismas capas de contenido, ID en cero) — es el
mecanismo que permite puntuar cold-start, algo que CF/Neural CF no pueden.
Torre de usuario = ID embedding simple. Primera corrida: un solo content
source (`resumen`), objetivo ranking (BCE + negative sampling), `emb_dim=64`,
`cs_drop=0.3`, 5 épocas, seed único — referencia antes de los ablations.

**Resultado — todos los modelos juntos:**

| Modelo | RMSE/MAE | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|---|
| Popularidad | 2.2399 / 1.5865 | 0.3973 | 0.2819 | 0.0000 | 0.2013 |
| CF clásico | 2.2132 / 1.5413 | 0.5654 | 0.4328 | 0.0024 | 0.2978 |
| Content-based | 2.2516 / 1.5800 | 0.1618 | 0.1067 | 0.1052 | 0.0617 |
| Neural CF | 2.2456 / 1.5729 | 0.5105 | 0.4056 | 0.0024 | 0.2688 |
| Two-Tower | (ranking, no comparable) | 0.5565 | 0.4515 | 0.0667 | 0.2714 |

**Lectura:** en el agregado, prácticamente empatado con CF clásico (NDCG
0.5565 vs 0.5654, Recall 0.4515 vs 0.4328) — no gana por paliza todavía. Lo
que sí confirma H1/H2 con esta primera corrida: es el único modelo **sin un
punto débil catastrófico** — 6.7% hitrate en cold-start (vs ~0% de CF/
Popularidad, aunque menos que el 10.5% de content-based puro) y 27.1% en
warm-start (entre Popularidad y CF, lejos del colapso de content-based puro
al 6.2%). Ningún baseline logra ser razonablemente bueno en ambos segmentos
a la vez — el Two-Tower sí, aunque todavía no domina en ninguno por
separado. Referencia antes de ablations (embedding size, cs_drop, fuentes
de contenido, multi-seed, plan sección 6.3) — no es el resultado final.

## 2026-09-06 — Ablation de fuentes de contenido: H4 confirmada

**Qué se hizo:** embeddings de `criticas_texto` agregados por libro (promedio
de los embeddings de cada crítica individual, ~1h en CPU sobre 105.401
críticas / 25.519 libros, cacheados en `data/processed/embeddings_criticas.npy`).
`two_tower.py` ahora acepta `content_source: resumen|criticas_texto|ambos`
(tabla de ablation, plan sección 6.3) — "ambos" concatena los dos vectores,
con cero en la fuente que le falte a un libro puntual.

**Resultado:**

| Two-Tower (content_source) | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| resumen | 0.5565 | 0.4515 | 0.0667 | 0.2714 |
| criticas_texto | **0.5838** | **0.4795** | 0.0843 | **0.2790** |
| ambos | 0.5753 | 0.4725 | **0.0953** | 0.2737 |

Para referencia, CF clásico (el mejor baseline puramente colaborativo)
daba NDCG@10=0.5654, Recall@10=0.4328 — **`criticas_texto` sola ya lo supera
en el agregado**, no solo empata como pasaba con `resumen`.

**Conclusión — confirma H4:** usar críticas de lectores reales como fuente
de contenido, en vez del `resumen` editorial, mejora al Two-Tower en todos
los ejes (agregado, cold-start y warm-start) — validando directamente la
hipótesis del director. Matiz importante: combinar ambas fuentes (`ambos`)
no es estrictamente mejor en todo — gana en cold-start (0.0953, el mejor de
los tres) pero pierde contra `criticas_texto` sola en el agregado y en
warm-start, probablemente porque la arquitectura actual (concatenar y
proyectar con la misma MLP sin tuning para el input más grande, 1536d) no
aprovecha del todo la señal combinada. No es "combinar siempre gana" — es
un resultado más matizado y honesto para la sección de discusión (Cap. 6).

## 2026-09-06 — Ablation `cs_drop` (sobre `criticas_texto`)

**Qué se hizo:** barrido de `cs_drop` (0.0 / 0.3 / 0.5 / 1.0) con
`content_source=criticas_texto` (la mejor fuente encontrada), un seed cada
uno, `emb_dim=64`, 5 épocas.

| cs_drop | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| 0.0 (colaborativo puro) | 0.5769 | 0.4783 | 0.0687 | 0.2815 |
| 0.3 (baseline) | 0.5838 | 0.4795 | 0.0843 | 0.2790 |
| 0.5 | 0.5786 | 0.4750 | 0.0847 | 0.2773 |
| 1.0 (contenido puro) | 0.5806 | 0.4750 | 0.0759 | 0.2825 |

**Lectura — con precaución:** diferencias chicas y no monótonas con un solo
seed por config (0.3 gana NDCG, 0.5 gana cold, 1.0 gana warm) — no alcanza
para concluir cuál `cs_drop` es "el mejor" sin repetir con multi-seed +
Wilcoxon (plan, sección 6.3, punto 2). Queda pendiente para cuando se corra
la validación estadística completa, no ahora.

**Nota aparte:** incluso con `cs_drop=0.0` el modelo saca 6.9% en cold-start
— un libro nunca visto en train siempre pasa por `get_cold_start_emb()` en
inferencia sin importar `cs_drop` (es una propiedad de la arquitectura, no
del hiperparámetro). Lo que `cs_drop` ajusta es qué tan bien la red de
contenido aprendió a funcionar sin el ID *durante entrenamiento* — no si
eso ocurre en test.

## 2026-09-06 — Ablation `emb_dim` (sobre `criticas_texto`, `cs_drop=0.3`)

| emb_dim | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| 32 | 0.5715 | 0.4685 | 0.0770 | 0.2744 |
| 64 (baseline) | **0.5838** | **0.4795** | **0.0843** | **0.2790** |
| 128 | 0.5689 | 0.4738 | 0.0724 | 0.2746 |

**Lectura:** a diferencia del ablation de `cs_drop`, acá `emb_dim=64` gana
en las 4 métricas de forma consistente — ni 32 (poca capacidad) ni 128 (más
parámetros sin más épocas/tuning para aprovecharlos) mejoran. Sigue siendo
una sola corrida por config, pero el patrón consistente en las 4 métricas
es más sugerente que el resultado mixto de `cs_drop`. `emb_dim=64` queda
como default razonable.

**Estado general de los ablations del Two-Tower:** fuentes de contenido
(hecho, H4 confirmada), `cs_drop` (hecho, sin patrón claro con 1 seed),
`emb_dim` (hecho, 64 gana consistente). Pendientes: multi-seed + Wilcoxon
(plan 6.3.2, necesario antes de afirmar nada de `cs_drop` con confianza),
objetivo `regression` para Two-Tower, splits de robustez (6.3.4), análisis
cualitativo (6.3.5).

## 2026-09-07 — Reproducibilidad + objetivo `regression` del Two-Tower

**Fix de reproducibilidad:** `TwoTowerRecommender.fit()` no llamaba a
`keras.utils.set_random_seed()` — `self.seed` solo controlaba el sampleo de
negativos (numpy), no la inicialización de pesos de Keras/torch. Dos
corridas con el mismo seed no daban resultados idénticos. Corregido —
aplica también a todos los resultados de multi-seed que se corran de acá en
adelante (los 5 seeds del punto anterior se corrieron ANTES del fix, así
que eran réplicas genuinamente independientes, no reproducibles por seed —
válido para medir varianza real entre entrenamientos, pero no reproducible
número a número).

**Objetivo `regression` para Two-Tower:** mismo patrón que Neural CF —
sin regularizar, RMSE=2.3332 (peor que el trivial, 2.3276) y NDCG=0.19.
A diferencia de Neural CF, acá aparece una **tensión real entre RMSE y
NDCG al regularizar**: subir `l2` mejora mucho el ranking (NDCG hasta 0.52
con l2=0.01) pero empeora el RMSE (hasta 3.41) — el producto punto de
embeddings no tiene término de sesgo, así que regularizar comprime la
escala necesaria para alcanzar valores 1-10, mientras que el orden relativo
(lo que mide NDCG) se vuelve más robusto. No es un bug a arreglar, es una
limitación real de esta arquitectura para la tarea de regresión — vale para
la discusión (Cap. 6). Config elegida (mejor RMSE encontrado):
`l2=0.0001, epochs=10`.

**RMSE/MAE final — todos los modelos con predicción de rating válida:**

| Modelo | RMSE | MAE |
|---|---|---|
| Trivial | 2.3276 | 1.6686 |
| CF clásico | **2.2132** | **1.5413** |
| Popularidad | 2.2399 | 1.5865 |
| Neural CF (regresión) | 2.2456 | 1.5729 |
| Two-Tower (regresión) | 2.2503 | 1.5765 |
| Content-based | 2.2516 | 1.5800 |

**Lectura:** Two-Tower (regresión) queda en el medio de la tabla — mejor
que el trivial y que content-based, pero no supera a CF clásico ni a
Popularidad en RMSE puro. Consistente con el resto de los resultados: la
ventaja del Two-Tower está en ranking y cold-start, no en calibrar el valor
exacto del rating — donde CF clásico (SVD, diseñado específicamente para
esto) sigue siendo el más fuerte.

## 2026-09-07 — Validación estadística H1: Two-Tower vs CF clásico (10 seeds)

**Qué se hizo:** [notebooks/multiseed_two_tower_vs_cf.py](notebooks/multiseed_two_tower_vs_cf.py),
10 seeds (42,1,2,3,4,5,6,7,8,9) de Two-Tower (mejor config: `criticas_texto`,
`cs_drop=0.3`, `emb_dim=64`, ranking) vs CF clásico, con el fix de
reproducibilidad ya aplicado (`keras.utils.set_random_seed`). Wilcoxon
pareado por usuario dentro de cada seed, y Wilcoxon + t-test pareados sobre
las 10 medias por seed (test de robustez multi-seed, plan sección 6.3.2).

**Resultado:**

| | NDCG@10 | Recall@10 |
|---|---|---|
| CF clásico | 0.5643 ± 0.0031 | 0.4312 ± 0.0030 |
| Two-Tower | 0.5752 ± 0.0056 | 0.4692 ± 0.0048 |
| Wilcoxon (10 seeds, pareado) | p=0.00195 | p=0.00195 |
| t-test pareado (10 seeds) | p=0.000053 | p<0.000001 |

Two-Tower gana en **10 de 10 seeds** en ambas métricas — con 5 seeds el
Wilcoxon quedaba en el límite (p=0.0625, el mínimo posible con n=5) aunque
el t-test ya daba significativo; con 10 seeds ambos tests confirman
significancia clara.

**Conclusión — H1 validada estadísticamente:** la ventaja del Two-Tower
sobre CF clásico en ranking no es un artefacto de un seed favorable — es
sistemática y estadísticamente significativa across 10 entrenamientos
independientes. Esta es la evidencia central para defender H1 en la tesis.

## 2026-09-07 — Ablation de fuentes de contenido también en `content_based.py`

**Por qué:** Matt pidió no dejar la conclusión de H4 apoyada en un solo
modelo (Two-Tower) — probar si `criticas_texto` también ayuda al
content-based puro (similaridad de coseno ponderada), no solo al Two-Tower.
`content_based.py` ahora acepta `content_source` (mismo mecanismo que
`two_tower.py`, reutiliza `load_content()`).

**Resultado — el patrón se invierte respecto al Two-Tower:**

| Content-based | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| resumen | **0.1618** | **0.1067** | **0.1052** | **0.0617** |
| criticas_texto | 0.0856 | 0.0745 | 0.0414 | 0.0368 |
| ambos | 0.1309 | 0.0900 | 0.1021 | 0.0480 |

**Conclusión — matiza H4, no la contradice:** para este modelo simple
(similaridad de coseno directa), `resumen` gana en todo — al revés de lo
que pasa en el Two-Tower (donde `criticas_texto` gana claro, ver ablation
anterior). Interpretación: `resumen` es un texto único y coherente con
estilo editorial uniforme, la similaridad de coseno entre resúmenes capta
bien la temática. `criticas_texto` es un promedio de muchas reseñas cortas
e informales de estilos distintos — promediarlas puede "emborronar" la
señal para un método de similaridad directa, mientras que el Two-Tower
tiene una MLP entrenable capaz de aprender a extraer la señal útil de ese
ruido. **H4 más precisa:** las críticas aportan más cuando el modelo puede
aprender a extraer señal de ellas (Two-Tower), no con similaridad directa
— esto refuerza, no debilita, el argumento a favor del Two-Tower como
arquitectura necesaria para aprovechar ese contenido.

## 2026-09-07 — H1 re-validada con `keras_rs` (BPR real): resultado más matizado

**Qué se hizo:** repetido el multi-seed (10 seeds) Two-Tower vs CF clásico
con la implementación migrada a `keras_rs` (`PairwiseLogisticLoss` +
`RemoveAccidentalHits`, ver más arriba). Esto **reemplaza** la conclusión
del 2026-09-07 anterior (basada en la implementación BCE pre-migración).

**Resultado:**

| Métrica | CF clásico | Two-Tower | Wilcoxon (10 seeds) | t-test pareado | TT gana |
|---|---|---|---|---|---|
| NDCG@10 | 0.5643 ± 0.0031 | 0.5625 ± 0.0044 | p=0.131 | p=0.219 | 2/10 seeds |
| Recall@10 | 0.4312 ± 0.0030 | **0.4621 ± 0.0038** | **p=0.00195** | **p<0.000001** | **10/10 seeds** |

**Conclusión — H1 parcialmente validada, resultado más honesto que antes:**
con la pérdida correcta (BPR), Two-Tower **no supera significativamente a
CF clásico en NDCG@10** (prácticamente empatados). En **Recall@10 sí gana
de forma clara y consistente** en los 10 de 10 seeds. La versión anterior
(BCE, pre-migración) mostraba una ventaja de Two-Tower en ambas métricas
que no se sostiene del todo con la implementación correcta — este resultado
reemplaza al anterior como la referencia válida.

**Posible explicación:** Recall@10 solo verifica si el ítem relevante
aparece en algún lugar del top-10 (sin importar la posición exacta), NDCG@10
pesa fuerte la posición (1er puesto vale mucho más que el 9no). Two-Tower
parece mejor logrando que más ítems relevantes entren al top-10 en general,
pero CF clásico sigue siendo más preciso ordenando los primeros puestos
exactos dentro de ese top-10. Para la tesis: H1 se sostiene en Recall, es
más débil en NDCG — vale la pena presentarlo así, matizado, en vez de
"Two-Tower gana en todo".

## 2026-09-07 — Tuning de CF clásico (para una comparación justa contra Two-Tower)

**Por qué:** Matt notó que CF clásico nunca se tuneó (corrió con los
defaults de `surprise`/`implicit` desde el primer día), mientras que Neural
CF y Two-Tower sí tuvieron tuning real — un desbalance que infla
artificialmente la ventaja de los modelos "nuevos" sobre el baseline más
fuerte (el mismo problema que señala Dacrema et al. 2019 sobre comparar
contra baselines mal tuneados).

**SVD (regresión) — sweep `n_factors`/`reg_all`:**

| n_factors | reg_all | RMSE |
|---|---|---|
| 50 (default) | 0.02 (default) | 2.2132 |
| 50 | 0.1 | 2.2010 |
| **50** | **0.15** | **2.2003** |
| 50 | 0.2 | 2.2012 |
| 50 | 0.3 | 2.2035 |

**ALS (ranking) — sweep `factors`/`regularization`:**

| factors | NDCG@10 | Recall@10 |
|---|---|---|
| 5 | 0.5502 | 0.4327 |
| 10 | 0.5763 | **0.4551** |
| 15 | 0.5761 | 0.4519 |
| **20** | **0.5786** | 0.4496 |
| 50 (default) | 0.5654-0.5660 | 0.4328-0.4335 |
| 100 | 0.5438-0.5443 | 0.4109-0.4110 |

Más factores **empeora** — sobreajusta dado el volumen de interacciones por
lector/libro de este dataset. `regularization` tuvo efecto menor que
`factors`.

**Config final (nuevos defaults de `CFClassicRecommender`):**
`svd_reg_all=0.15` (RMSE 2.2132→2.2003), `als_factors=20` (NDCG@10
0.5654→0.5786, Recall@10 0.4328→0.4496). Con esto CF clásico queda tuneado
con seriedad estadística acorde al plan (sección 6.2) antes de comparar
contra el Two-Tower — la comparación de H1 se re-corre con esta config
(ver entrada siguiente).

## 2026-09-07 — H1 FINAL: CF tuneado vs Two-Tower (BPR) — trade-off real, no "gana uno"

**Qué se hizo:** repetido el multi-seed (10 seeds) con CF clásico ya
tuneado (`svd_reg_all=0.15`, `als_factors=20`) vs Two-Tower migrado a
`keras_rs`. **Esta es la comparación definitiva de H1** — reemplaza las
dos entradas anteriores del 2026-09-07 (la primera con CF sin tunear y BCE,
la segunda con CF sin tunear y BPR).

**Resultado:**

| Métrica | CF (tuneado) | Two-Tower | Wilcoxon (10 seeds) | t-test pareado | Ganador |
|---|---|---|---|---|---|
| NDCG@10 | **0.5734 ± 0.0044** | 0.5625 ± 0.0044 | p=0.00195 | p=0.000003 | **CF, 10/10 seeds** |
| Recall@10 | 0.4447 ± 0.0041 | **0.4621 ± 0.0038** | p=0.00195 | p<0.000001 | **Two-Tower, 10/10 seeds** |

Ambas direcciones son claramente significativas — no es ruido en ninguna.

**Conclusión — H1 se sostiene parcialmente, con un trade-off honesto y
defendible:** una vez que ambos modelos reciben el mismo nivel de rigor
(CF tuneado con seriedad estadística, Two-Tower con la pérdida de ranking
correcta), no hay un ganador absoluto en ranking agregado. CF clásico sigue
siendo más preciso ordenando los primeros puestos exactos (NDCG); Two-Tower
mete más ítems relevantes dentro del top-10 en términos generales (Recall).
Sumado a lo ya establecido en cold-start (CF/Popularidad ~0% de hitrate,
Two-Tower 6-9%, content-based >10%) — el argumento a favor del Two-Tower no
es "gana en ranking puro", es que ofrece una solución más **equilibrada y
práctica**: cubre un caso (cold-start) que CF estructuralmente no puede
tocar, con un costo modesto en precisión de tope exacto (NDCG) y una
ganancia real en cobertura (Recall). Esta es la historia a defender en el
Capítulo 6 — más matizada y creíble que "el modelo propuesto gana en todo".

## 2026-09-07 — Ablations del Two-Tower re-corridos con `keras_rs` (BPR)

**Qué se hizo:** los tres ablations (fuentes de contenido, `cs_drop`,
`emb_dim`) corridos antes de migrar a `keras_rs` quedaron con la
implementación BCE vieja — se re-corrieron con BPR real. **Reemplazan** las
entradas de ablations del 2026-09-06.

**Fuentes de contenido:**

| content_source | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| resumen | 0.5529 | 0.4528 | 0.0955 | 0.2664 |
| criticas_texto | 0.5643 | 0.4660 | 0.0942 | 0.2705 |
| **ambos** | **0.5703** | **0.4759** | **0.1013** | 0.2692 |

Con BPR, `ambos` ahora gana en casi todo — diferente de la implementación
BCE anterior, donde `criticas_texto` sola ganaba en agregado y `ambos` solo
se destacaba en cold-start.

**`cs_drop`:**

| cs_drop | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| 0.0 | 0.5612 | 0.4648 | 0.0944 | 0.2708 |
| 0.3 | 0.5643 | 0.4660 | 0.0942 | 0.2705 |
| 0.5 | 0.5637 | 0.4662 | 0.0889 | 0.2713 |
| 1.0 | **0.5721** | **0.4747** | 0.0748 | **0.2796** |

`cs_drop=1.0` gana en ranking agregado pero **pierde** en cold-start
(contraintuitivo). Sigue siendo 1 seed por config — no confiar en esto sin
multi-seed, mismo problema que la vez anterior.

**`emb_dim`:**

| emb_dim | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| 32 | 0.5516 | 0.4539 | 0.0894 | 0.2659 |
| 64 | 0.5643 | 0.4660 | 0.0942 | 0.2705 |
| **128** | **0.5755** | **0.4750** | **0.0973** | **0.2726** |

`128` gana en todo con BPR (antes ganaba `64` con BCE) — parece que con un
objetivo de entrenamiento más exigente, la capacidad extra se aprovecha
mejor.

**Siguiente paso:** probar la combinación `content_source=ambos` +
`emb_dim=128` (manteniendo `cs_drop=0.3` por la duda sobre ese resultado)
con multi-seed, para ver si mejora de forma consistente antes de fijarla
como config final del Two-Tower.

## 2026-09-07 — Auditoría de integridad de datos: hallazgos y fixes

**Qué se hizo:** primera auditoría sistemática de integridad (antes todo lo
que encontramos fue reactivo). Chequeos: leakage train/test, duplicados por
PK en todas las tablas, integridad referencial (huérfanos), rangos de
valores, calidad de texto (`criticas.texto`, `resumen`, `titulo`/`autor`,
campos de `lectores`), y validación del modelo de embeddings en español.

**Hallazgos:**
- 1 caso de overlap train/test (`pirolito`/`frankenstein-1`) — verificado
  benigno: mismo rating, fechas genuinamente distintas (2017 vs 2025), el
  lector re-puntuó el mismo libro años después. No es leakage.
- 0 duplicados por PK en ninguna tabla.
- **245 libros y 7 lectores huérfanos** (referenciados en `interacciones`
  sin fila propia en `libros`/`lectores`) — verificado en vivo que son
  entidades reales (status 200, título/editorial reales). Causa: `03` nunca
  registraba libros nuevos descubiertos en el historial de un lector (mismo
  tipo de bug que ya habíamos arreglado en `04` para lectores). **Arreglado**:
  parcheado `03_update_interacciones.py` (`INSERT OR IGNORE INTO libros`),
  backfill completo vía scraping dirigido. Quedó 1 caso irrecuperable
  (`culpa-vuestra`, 404 — el libro fue removido del sitio).
- `anio_edicion=201` en 1 fila — trivial, no usado como feature, no se tocó.
- `criticas.texto`: calidad muy buena (mediana 227 caracteres, texto
  coherente en una muestra de 15 al azar). Solo 65/105.401 (0.06%) son
  reseñas de ≤5 caracteres, y son reacciones cortas reales de usuarios
  ("Bien", "Wow", "10/10"), no basura.
- **2.171 libros con `resumen` no nulo pero VACÍO** (`""` o solo espacios)
  — pasaban el chequeo `.notna()` de `build_universe()` como si tuvieran
  metadata completa, y generaban embeddings degenerados en
  `content_based.py`/`two_tower.py`. **Arreglado**: `clean_libros()` ahora
  normaliza string vacío a `NaN`; cache de embeddings filtrado (sin
  re-encodear, solo se sacaron las 2.174 filas correspondientes).
- `titulo`/`autor`/`editorial`/`lectores.nombre`/`genero`: muy limpios
  (<0.3% de problemas). `lectores.genero`/`vive_en` tienen valores tipo
  `"-"`/`"¿?"` (opciones de "no especificado" del propio sitio, no basura)
  — no normalizados a NaN, pero esos campos no se usan como feature en
  ningún modelo, no es urgente.

**Validación del modelo de embeddings (`paraphrase-multilingual-mpnet-base-v2`)
en español:** prueba de vecinos más cercanos con libros conocidos — Harry
Potter → otros Harry Potter (0.83-0.84 similaridad), Orgullo y Prejuicio →
"Romántica, erótica" casi exclusivamente (incluye un libro literalmente
llamado "El viaje de Darcy"). Funciona bien en español. **Limitación real
encontrada:** `max_seq_length=128` tokens — ~80% de los resúmenes lo
exceden (promedio real 211 tokens en una muestra), y las críticas mucho
más (hasta 11.791 caracteres). El modelo trunca el resto. Aun así, las
pruebas de similaridad salen coherentes — probablemente porque el género/
temática se establece al principio del texto. Limitación real para el
Capítulo 6, no invalida los resultados pero vale la pena mencionarla.

**Impacto de los fixes en los resultados:** universo bajó de 50.772 a
48.868 libros (-3.7%). Todos los baselines re-corridos dan números casi
idénticos a antes de los fixes (diferencias de milésimas en RMSE/NDCG) —
confirma que los fixes sacaron ruido sin cambiar ninguna conclusión
cualitativa. Igual, todo lo corrido con el universo/embeddings viejos
(baselines, ablations del Two-Tower, comparaciones multi-seed) se re-corrió
con los datos ya corregidos para tener los números finales correctos.

## 2026-09-07 — Fix metodológico: separar validación de test (evitar leakage)

**Problema encontrado:** todo el tuning hecho hasta ahora (CF: `n_factors`/
`reg_all`/`factors`; Neural CF: `l2`/épocas; Two-Tower: `content_source`/
`cs_drop`/`emb_dim`) se eligió mirando directamente las métricas sobre
`test` — data leakage real. El número final reportado quedaba
optimistamente sesgado, y la comparación entre "nuestro mejor config" vs
"el resto" no era limpia.

**Fix:** [src/data/splitting.py](src/data/splitting.py) — `tuning_split()`
(reusa `robustness_split`): `train_tune` (≤2022) para entrenar, `validation`
(2023-2024) para elegir hiperparámetros. `test` (2025+) se usa **una sola
vez**, al final, con el modelo reentrenado sobre TODO train (≤2024) y la
config ya fijada por validación.

**Re-tuning con `train_tune`/`validation`:**

CF — SVD: `n_factors=50, reg_all=0.1` (antes, con test: `reg_all=0.15`,
similar no idéntico). ALS: `factors=10, regularization=0.05` (antes:
`factors=20` — el óptimo se corrió un poco, esperable al cambiar de
ventana).

Two-Tower:

| content_source | NDCG@10 | Recall@10 | Hit cold |
|---|---|---|---|
| resumen | 0.6901 | 0.5920 | 0.1472 |
| **criticas_texto** | **0.7128** | **0.6179** | **0.1803** |
| ambos | 0.7087 | 0.6195 | 0.1744 |

`criticas_texto` sola gana en NDCG Y en cold-start (antes, con test, había
ganado `ambos`) — más simple y mejor, se adopta como config final.

| cs_drop | NDCG@10 | Recall@10 | Hit cold |
|---|---|---|---|
| 0.0 | 0.7047 | 0.6173 | 0.1709 |
| 0.3 | 0.7072 | 0.6198 | 0.1789 |
| 0.5 | 0.7072 | 0.6191 | 0.1719 |
| 1.0 | 0.7127 | 0.6251 | 0.1692 |

Mismo patrón contraintuitivo que con test: `cs_drop=1.0` gana NDCG/Recall
pero pierde en cold-start. **Al repetirse en una ventana de validación
totalmente independiente, deja de parecer ruido de un seed** — es un efecto
real. Se elige `cs_drop=0.3` de todos modos: prioriza cold-start, que es el
argumento central del Two-Tower (H2), sobre un 0.8% extra de NDCG.

| emb_dim | NDCG@10 | Recall@10 | Hit cold |
|---|---|---|---|
| 32 | 0.6990 | 0.6077 | 0.1624 |
| 64 | 0.7088 | 0.6223 | 0.1764 |
| **128** | **0.7171** | **0.6254** | **0.1875** |

`128` gana en todo, consistente con el resultado anterior (con test).

**Config final del Two-Tower** (elegida SIN mirar test):
`content_source=criticas_texto, cs_drop=0.3, emb_dim=128`.

**Única evaluación legítima sobre test** (train completo ≤2024 →
reentrenar → test, una sola vez, seed=42):

| | CF (tuneado en validación) | Two-Tower (config final) |
|---|---|---|
| RMSE | 2.2022 | *(no comparable, ranking)* |
| NDCG@10 | **0.5684** | 0.5618 |
| Recall@10 | 0.4470 | **0.4656** |
| Hit cold | 0.0024 | **0.0953** |
| Hit warm | **0.2984** | 0.2680 |

**Confirmación estadística final (10 seeds, config fija elegida por
validación, nunca por test) — este es el resultado definitivo de H1:**

| Métrica | CF | Two-Tower | Wilcoxon | t-test | Ganador |
|---|---|---|---|---|---|
| NDCG@10 | **0.5691 ± 0.0036** | 0.5617 ± 0.0040 | p=0.00195 | p=0.000069 | CF, 10/10 seeds |
| Recall@10 | 0.4468 ± 0.0032 | **0.4606 ± 0.0047** | p=0.00195 | p=0.000017 | Two-Tower, 10/10 seeds |

Prácticamente idéntico al resultado obtenido antes del fix de leakage —
tranquilizador: el hallazgo cualitativo (trade-off real, no "gana uno") ya
era correcto, ahora es además metodológicamente defendible sin reparos.
**H1 se sostiene parcialmente y este es el número a citar en la tesis.**

## 2026-09-07 — Robustez temporal: el patrón de H1 se replica en ventana independiente

**Qué se hizo:** el split de validación (train≤2022/2023-24) ya se usó para
elegir hiperparámetros, así que no sirve como chequeo de robustez
independiente. Se probó una ventana adicional, nunca tocada hasta ahora:
`train≤2023 / test=2024` (446.983 / 14.529 filas), con la config final de
cada modelo (CF tuneado, Two-Tower `criticas_texto`/`cs_drop=0.3`/`emb_dim=128`).

| | CF | Two-Tower |
|---|---|---|
| NDCG@10 | **0.6304** | 0.6235 |
| Recall@10 | 0.5688 | **0.5804** |
| Hit cold | 0.0627 | **0.2046** |
| Hit warm | **0.3973** | 0.3629 |

**Conclusión:** el mismo patrón cualitativo del split principal (CF gana
NDCG/warm, Two-Tower gana Recall/cold-start) se replica exactamente en esta
ventana independiente — la brecha de cold-start incluso se agranda (20.5%
vs 6.3%, más pronunciada que en el split principal). Buena evidencia de que
H1 no es un artefacto de un corte temporal particular.

## 2026-09-07 — Análisis cualitativo (plan, sección 6.3.5)

**Qué se hizo:** [notebooks/analisis_cualitativo.py](notebooks/analisis_cualitativo.py)
— 3 casos de usuario (muy activo, cold-start, gustos nicho), top-5 de cada
modelo (Popularidad, CF, Content-based, Two-Tower) entrenado sobre train
completo, contra lo que el lector realmente puntuó en test. Resultado
completo en [notebooks/analisis_cualitativo_resultados.txt](notebooks/analisis_cualitativo_resultados.txt).

**Caso 1 — Muy activo** (`lohengrin`, 2.262 interacciones en train, domina
Histórica y aventuras): Popularidad da bestsellers genéricos sin relación;
CF da 5 libros de Harry Potter seguidos, sin conexión con el historial real
del usuario; Content-based falla por completo ("Plantas medicinales",
"Aprende coreano fácil" — la señal se diluye entre 2.262 libros de todo
tipo); **Two-Tower acierta el género dominante** (Histórica y aventuras:
El Faraón Negro, Alatriste, Circo Máximo) — el mejor de los cuatro acá.

**Caso 2 — Cold-start de lector** (`tommycaceres`, 0 interacciones en
train): ningún modelo tiene señal real. CF y Two-Tower devuelven
literalmente la misma lista — el fallback `candidatos[:k]` cuando el
lector no está en `lector_idx`. **Hallazgo importante:** la recomendación
"distinta" de content-based en este caso NO es señal real — es un
artefacto de cómo `np.argsort` desempata cuando todos los scores son
iguales (media_global constante, porque no hay interacciones para ponderar).
Confirma en un caso concreto algo que ya estaba en el diseño: H2/H3 cubren
cold-start de **ítem**, no de **lector** — ningún modelo de los que
implementamos resuelve un lector completamente nuevo.

**Caso 3 — Gustos nicho** (`jdebabel`, 15 interacciones, domina Poesía/
teatro): Popularidad y CF totalmente fuera de tema; **Content-based acierta
de lleno** — los primeros 3 resultados son una colección de poesía real
("Inventario I/II"); Two-Tower se acerca (Ensayo, temas intelectuales) pero
menos preciso que content-based en este nicho específico.

**Conclusión:** historia coherente para el Capítulo 5 — cada modelo tiene
un punto fuerte claro y distinto: Two-Tower para usuarios con historial
rico y género dominante, content-based para nichos muy específicos con
poca densidad colaborativa (donde CF no tiene suficientes co-valoraciones
para aprender), y ningún modelo resuelve cold-start de lector — solo de
ítem, que es exactamente lo que H2 se propone medir.

**Dato estructural para las próximas comparaciones:** 24.7% de las filas de
test tienen un libro con 0 valoraciones en train (cold-start real), 43.2%
tienen menos de 5. Es el segmento donde CF puro no puede aportar nada y
donde H2 (Two-Tower/content-based degradan menos) debería notarse — a partir
de CF, particionar las métricas en cold-start vs warm-start en vez de mirar
solo el agregado.

## 2026-09-08 — RMSE del Two-Tower (regresión), completado con la metodología correcta

**Por qué:** al armar el informe consolidado, quedó un hueco — el único RMSE
que existía para el Two-Tower (objetivo `regression`, l2=0.0001/epochs=10,
2.2503) se había elegido mirando `test` directamente, antes del fix de
leakage (sección "Fix metodológico") y de la auditoría de integridad. Nunca
se rehizo con `train_tune`/`validation`. Matt lo notó al revisar el informe.

**Re-tuning con `train_tune`/`validation`** (`content_source=criticas_texto`,
`emb_dim=128`, igual que la config final de ranking):

| l2 | epochs | RMSE (validación) |
|---|---|---|
| 0.0 | 5 | 2.0293 |
| 0.0001 | 10 | 1.8653 |
| 0.001 | 10 | 1.8659 |
| **0.01** | **10** | **1.8646** |
| 0.01 | 5 | 2.0287 |

`l2=0.01, epochs=10` gana (por muy poco margen sobre `0.0001`).

**Única evaluación legítima sobre test:** RMSE=2.2372, MAE=1.5550.

| Modelo | RMSE | MAE |
|---|---|---|
| Trivial | 2.3276 | 1.6686 |
| CF clásico | **2.2022** | **1.5267** |
| **Two-Tower (regresión)** | **2.2372** | **1.5550** |
| Popularidad | 2.2398 | 1.5864 |
| Neural CF (regresión) | 2.2499 | 1.5744 |
| Content-based (resumen) | 2.2530 | 1.5819 |

**Conclusión:** con la config bien elegida, el Two-Tower en regresión queda
segundo mejor en RMSE (solo detrás de CF clásico), superando a Popularidad,
Neural CF y Content-based — mejor posicionamiento que el número stale
anterior (2.2503, que quedaba en el medio de la tabla). Este es el RMSE a
citar en la tesis para el Two-Tower.

**Hallazgo:** las filas con fecha inválida en `interacciones` subieron de 1 a
**37**. Causa: el fix que le hicimos a `04_update_libros.py` (antes muerto
por el bug de xpath) ahora sí inserta interacciones vía críticas de libro,
pero usa el mismo campo de fecha *relativa* que `criticas`/`05`
("hace 2 meses"), mientras que `03_update_interacciones.py` guarda fecha
*absoluta* (`dd-mm-yyyy`) desde la página de puntuaciones del lector — dos
formatos de fecha distintos conviviendo en la misma tabla. Volumen
irrelevante hoy (37 de 482.073, 0.008%) y ya se descartan automáticamente en
`clean_interacciones()` (mismo mecanismo que la fila original). Si un futuro
refresh trae muchas más interacciones vía críticas, este número podría crecer
y ahí sí valdría la pena parsear fechas relativas en vez de descartarlas.

## 2026-09-08 — Intentos de mejorar el Two-Tower: hard negative mining, LR schedule, y bug de cobertura en `content_source`

**Contexto:** Matt pidió explícitamente intentar mejorar el Two-Tower en
ranking antes de dar los resultados por cerrados. Se probaron tres ideas,
todas con `train_tune`/`validation` (sin tocar test).

**1) Hard negative mining (`keras_rs.layers.HardNegativeMining`):**
resultado negativo. `num_hard_negatives=20` dio NDCG=0.6819 en validación
contra el baseline 0.7207 (`criticas_texto`, sin hard negatives) — empeora.
Con `pool=50` (más negativos para minar de ahí los duros) el pipeline actual
explota en memoria: `two_tower.py` arma `content_matrix` completo en RAM
`(n_filas_train, list_size, content_dim)` antes de entrenar, sin batching, y
a pool=50 eso son ~56 GB. No se rediseñó el pipeline para batchear esto — se
abandona la dirección, hard negatives no ayuda aquí (probablemente porque el
modelo necesita más épocas/curriculum para aprovechar negativos más difíciles,
no evaluado por tiempo) y además tiene un techo de escalabilidad real con la
implementación actual.

**2) LR warmup + cosine decay** (`CosineDecay` con `warmup_epochs=2`):

| lr_schedule | epochs | ndcg | recall | hit_cold | hit_warm |
|---|---|---|---|---|---|
| No (baseline) | 5 | 0.7207 | 0.6269 | 0.1826 | 0.2871 |
| Sí | 10 | 0.7186 | 0.6277 | 0.1865 | 0.2859 |
| Sí | 15 | 0.7225 | 0.6300 | 0.1849 | 0.2880 |
| Sí | 20 | 0.7229 | 0.6300 | 0.1850 | 0.2880 |
| Sí | 30 | 0.7236 | 0.6299 | 0.1852 | 0.2868 |

Mejora real pero modesta (+0.003 NDCG, +0.003 recall) y a costa de ~2.5x más
épocas/tiempo de entrenamiento. Ganancia marginal, no cambia el resultado
cualitativo de H1.

**3) Bug de cobertura en `content_source` (el hallazgo importante):**
Matt preguntó si valía la pena usar `resumen` dado que tiene nulos. Al
revisar la cobertura real: `content_source="criticas_texto"` solo tiene
embeddings reales para 25.519 de los 48.868 libros del universo (el resto
directamente no tiene score de contenido, quedan siempre al final del
ranking aunque el lector sí los haya puntuado en test) — un 49% del universo
compitiendo en desventaja artificial. Esto invalidaba también la comparación
anterior `criticas_texto` vs `ambos`, porque `ambos` (al unir ambos índices)
sí tenía cobertura completa desde el principio — no era una comparación
justa entre fuentes, era en parte una comparación entre "cobertura completa"
vs "cobertura parcial".

**Fix:** se agregó `content_source="criticas_con_fallback"` en
[two_tower.py](src/models/two_tower.py) — usa crítica cuando existe y cae a
resumen cuando no (mismo modelo de embeddings, 768d, para ambas fuentes, así
que es válido mezclar). Cobertura completa del universo sin mezclar dos
libros de un mismo espacio.

**Comparación justa (las tres fuentes con cobertura completa, `train_tune`/`validation`):**

| content_source | ndcg | recall | hit_cold | hit_warm |
|---|---|---|---|---|
| resumen | 0.6948 | 0.5974 | 0.1550 | 0.2852 |
| **ambos** | **0.7177** | **0.6277** | **0.1879** | 0.2847 |
| criticas_con_fallback | 0.7117 | 0.6221 | 0.1869 | 0.2815 |

**Conclusión:** con cobertura pareja, `ambos` (resumen + crítica
concatenados) es la mejor fuente de contenido — no `criticas_texto` como
parecía antes. Tiene sentido: usa toda la información textual disponible por
libro en vez de una sola fuente. Se adopta `content_source="ambos"` como
config final del Two-Tower. Nota: el NDCG de `ambos` con cobertura completa
(0.7177) es comparable al viejo número de `criticas_texto` con cobertura
parcial (0.7207) — la diferencia de ~0.003 no alcanza para justificar la
fuente con hueco de cobertura, y con `ambos` no hay ningún libro sin score.

**LR schedule sobre `content_source="ambos"`:** no suma nada, a diferencia de
sobre `criticas_texto` (donde daba +0.003 NDCG modesto). Con `ambos`, el LR
schedule queda plano o levemente peor:

| lr_schedule | epochs | ndcg | recall | hit_cold | hit_warm |
|---|---|---|---|---|---|
| No | 5 | **0.7196** | **0.6298** | **0.1933** | 0.2832 |
| Sí | 15 | 0.7175 | 0.6270 | 0.1885 | 0.2846 |
| Sí | 20 | 0.7192 | 0.6249 | 0.1886 | 0.2836 |

**Config final del Two-Tower (ranking):** `content_source="ambos"`,
`lr_schedule=False`, `epochs=5`, `cs_drop=0.3`, `emb_dim=128` -- la versión
más simple es también la mejor una vez corregido el bug de cobertura. Queda
pendiente correr la confirmación estadística de 10 seeds contra CF (mismo
patrón que `multiseed_two_tower_vs_cf.py`) con esta config actualizada antes
de reportar un número final de test, ya que `content_source` cambió de
`criticas_texto` a `ambos`.

## 2026-09-08 — Neural CF: mismo protocolo de validación que el resto de los modelos

**Por qué:** Matt notó que Neural CF era el único modelo cuyo tuning nunca se
había rehecho con `train_tune`/`validation` tras el fix de leakage —
quedaban los valores elegidos originalmente mirando test. Se corrigió para
que todos los modelos usen exactamente el mismo protocolo.

**Regresión** (`l2`, `epochs`, sobre validación):

| l2 | epochs | RMSE | MAE |
|---|---|---|---|
| 0.0 | 5 | 1.8765 | 1.3731 |
| 0.0001 | 10 | 1.8793 | 1.3706 |
| 0.001 | 10 | 1.8620 | 1.3598 |
| 0.01 | 10 | 1.8612 | 1.3562 |
| **0.01** | **20** | **1.8564** | **1.3518** |
| 0.01 | 30 | 1.8587 | 1.3533 |
| 0.02 | 20 | 1.8703 | 1.3634 |

`l2=0.01, epochs=20` gana (a partir de ahí, más épocas vuelve a sobreajustar
levemente). Cambia el default de `epochs=10` a `epochs=20` en
[neural_cf_regression_v1.yaml](configs/runs/neural_cf_regression_v1.yaml).

**Ranking** (`epochs`, `l2=0.0` fijo -- ya sabíamos que regularizar rompe
esta variante):

| epochs | ndcg | recall | hit_cold | hit_warm |
|---|---|---|---|---|
| **5** | **0.6747** | **0.5744** | 0.0812 | **0.2927** |
| 10 | 0.6680 | 0.5680 | 0.0812 | 0.2893 |
| 15 | 0.6457 | 0.5520 | 0.0812 | 0.2812 |
| 20 | 0.6493 | 0.5590 | 0.0812 | 0.2824 |

`epochs=5` (el default que ya estaba) resulta ser el mejor -- más épocas solo
empeora (sobreajuste), así que no hace falta tocar
[neural_cf_ranking_v1.yaml](configs/runs/neural_cf_ranking_v1.yaml). Nota:
`hit_cold` no se mueve con epochs (0.0812 fijo) porque Neural CF es puramente
colaborativo (solo IDs) -- no tiene ninguna señal de contenido para libros
sin interacciones en train, coherente con lo ya documentado en H2.

**Conclusión:** con el mismo protocolo de validación que CF clásico y
Two-Tower, Neural CF queda con `regression`: l2=0.01/epochs=20 y `ranking`:
l2=0.0/epochs=5 (sin cambios).

**Única evaluación legítima sobre test** (train completo ≤2024 → reentrenar
→ test, una sola vez, seed=42), junto con el Two-Tower ya con
`content_source=ambos`:

| Modelo | RMSE | MAE | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|---|---|
| Neural CF (regresión, l2=0.01/epochs=20) | 2.2485 | 1.5762 | — | — | — | — |
| Neural CF (ranking, epochs=5) | — | — | 0.5150 | 0.4071 | 0.0024 | 0.2713 |
| Two-Tower (ranking, `content_source=ambos`) | — | — | **0.5652** | **0.4652** | **0.1046** | 0.2661 |
| CF clásico (referencia, sin cambios) | 2.2022 | 1.5267 | 0.5684 | 0.4470 | 0.0024 | 0.2984 |

**Lecturas:**
- Neural CF (regresión) apenas se mueve vs el número stale anterior (2.2499
  → 2.2485) — el re-tuning con validación no cambia su posición en la tabla
  de RMSE (sigue por detrás de CF, Two-Tower, Popularidad y Content-based).
- Neural CF (ranking) tampoco cambia casi nada (0.5105→0.5150 NDCG) porque
  `epochs=5` ya era el default y resultó ser también el óptimo — el fix acá
  fue de método (confirmar con validación, no de resultado).
- **El cambio real es el Two-Tower con `content_source=ambos`:** NDCG sube
  de 0.5618 (`criticas_texto`, número citado en la sección de robustez
  temporal) a 0.5652, y hit_cold sube de 0.0953 a 0.1046 -- mejora modesta
  pero en la dirección correcta y en TODAS las métricas relevantes, y ahora
  la brecha de NDCG contra CF se achica de 0.0066 a solo 0.0032. El patrón
  cualitativo de H1 (CF gana NDCG/hit_warm, Two-Tower gana Recall/hit_cold)
  se sostiene igual, pero con un Two-Tower más cerca de CF en su punto más
  débil.

**Pendiente:** re-correr la confirmación estadística de 10 seeds
(Two-Tower vs CF) con `content_source=ambos` para reemplazar el número de
H1 citado en la tesis -- el de un solo seed ya mejora, pero el resultado
"oficial" de H1 debe volver a confirmarse con múltiples seeds antes de
cerrar este capítulo.

## 2026-09-08 — H1 reconfirmada con `content_source=ambos`: la brecha de NDCG deja de ser significativa (SUPERADA por el fix del evaluador, ver entrada posterior)

**Qué se hizo:** repetido el multi-seed (10 seeds, mismo protocolo que la
sección "H1 FINAL" del 2026-09-07 -- `multiseed_two_tower_vs_cf.py`, seeds
42,1..9, sobre test, config elegida sin mirar test) pero con el Two-Tower ya
corregido a `content_source=ambos` en vez de `criticas_texto`.

**Resultado:**

| Métrica | CF (tuneado) | Two-Tower (`ambos`) | Wilcoxon (10 seed-means) | t-test pareado | Ganador |
|---|---|---|---|---|---|
| NDCG@10 | **0.5690 ± 0.0025** | 0.5653 ± 0.0060 | p=0.0840 | p=0.0716 | CF gana en 8/10 seeds, pero **ya no es estadísticamente significativo** |
| Recall@10 | 0.4415 ± 0.0034 | **0.4689 ± 0.0058** | p=0.00195 | p=0.000002 | **Two-Tower, 10/10 seeds, muy significativo** |

Comparado con el resultado citado el 2026-09-07 (`criticas_texto`: NDCG
CF=0.5734 vs TT=0.5625, p=0.00195/0.000003, **10/10 seeds** a favor de CF):
el fix de cobertura no solo mejora el NDCG puntual del Two-Tower, cambia la
conclusión estadística. Con `ambos`, CF sigue ganando NDCG en promedio (8 de
10 seeds), pero la diferencia ya no se sostiene con confianza estadística
(p=0.07-0.08, por encima de 0.05) -- son estadísticamente indistinguibles en
NDCG. Recall se mantiene exactamente igual de sólido a favor de Two-Tower
(10/10 seeds, p<0.001 en ambos tests).

**Conclusión -- versión final de H1 para la tesis:** con la config
correctamente elegida (`content_source=ambos`, sin sesgo de cobertura), el
Two-Tower **empata con CF en NDCG@10 y gana claramente en Recall@10**, además
de conservar su ventaja estructural en cold-start (H2, sin cambios: CF/Pop
~0% hitrate, Two-Tower/content-based >10%). Es una historia todavía mejor
que la del 2026-09-07 ("CF gana NDCG, Two-Tower gana Recall") -- el
trade-off se reduce a "Two-Tower iguala en precisión de ranking y aporta
cobertura + cold-start que CF no puede", sin ninguna desventaja clara. **Este
es el resultado definitivo a citar en el Capítulo 6**, reemplaza el de
`criticas_texto`.

## 2026-09-08 — Combinaciones de torre de item: solo-ID vs solo-contenido vs híbrida (SUPERADA -- números con fuga de críticas; la conclusión "el contenido carga casi todo" era la fuga, ver "Resultados post-fix" parte 3)

**Qué se hizo:** a pedido de Matt ("probemos distintas combinaciones de
torres"), se agregaron dos arquitecturas nuevas de torre de item en
[two_tower.py](src/models/two_tower.py) para aislar qué aporta cada mitad de
la torre híbrida actual:
- `IDOnlyItemTower` (`content_source=None`): solo embedding de ID, sin
  `content_net`. Mismo techo de cold-start que CF/Neural CF (no puede
  puntuar libros nunca vistos en train).
- `ContentOnlyItemTower` (`use_id=False`): solo MLP sobre contenido, sin
  embedding de ID. Sin problema de cold-start (cualquier libro con contenido
  se puntúa igual, visto o no en train) -- más parecido a `content_based.py`
  pero el MLP se entrena end-to-end contra la pérdida de ranking, no contra
  similaridad coseno cruda.

**Resultado** (`train_tune`/`validation`, evaluador ya arreglado,
`content_source=ambos` donde aplica, `emb_dim=128`):

| Torre de item | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| Solo ID | 0.3450 | 0.2671 | 0.0106 | 0.2122 |
| Solo contenido | 0.3994 | 0.3347 | 0.0996 | **0.2168** |
| **Híbrida (actual)** | **0.4020** | 0.3346 | **0.1218** | 0.2101 |

**Lecturas:**
- Solo-ID confirma que sin contenido el Two-Tower cae a un piso muy similar
  al de CF/Neural CF -- misma arquitectura de torres pero sin la mitad de
  contenido pierde ~0.05 de NDCG y el cold-start baja al 1% (ruido, igual
  que CF/Neural CF), consistente con que esa capacidad viene 100% del
  contenido, no de la arquitectura ID+producto-punto en sí.
- Solo-contenido por sí solo ya casi iguala a la híbrida en NDCG/Recall
  (0.3994/0.3347 vs 0.4020/0.3346) y de hecho le gana por poco en hit_warm
  (0.2168 vs 0.2101) -- el contenido solo carga casi todo el peso del
  resultado.
- La híbrida gana donde más importa: hit_cold sube de 0.0996 (solo
  contenido) a 0.1218 -- el embedding de ID, aunque solo, no puntúa nada en
  cold-start, sí ayuda a distinguir mejor los ítems calientes cuando se
  combina con contenido, mejorando el cold-start más que cualquiera de las
  dos mitades solas (posible efecto de regularización/complementariedad,
  no un simple promedio).

**Conclusión:** la arquitectura híbrida actual (ID + contenido) sigue siendo
la mejor opción, pero el margen sobre "solo contenido" es chico -- la mayor
parte del rendimiento viene del contenido, no del embedding de ID. Esto es
un resultado honesto para el Cap. 6: el argumento del Two-Tower no es tanto
"la arquitectura de dos torres es mágica", sino "el contenido bien
incorporado explica casi todo, y el ID aporta un extra real pero acotado,
concentrado en cold-start".

## 2026-09-08 — Torre de usuario con contenido: resultado negativo (números con fuga de críticas; la conclusión se confirma sin fuga, ver "Resultados post-fix" parte 3)

**Qué se hizo:** siguiendo la idea propuesta por Matt de hacer simétrica la
arquitectura (hoy la torre de usuario es solo un embedding de ID, sin
contenido, mientras la de item mezcla ID+contenido), se implementó
`ContentUserTower` en [two_tower.py](src/models/two_tower.py) -- mismo
patrón que `ContentItemTower` (mitad ID, mitad MLP sobre contenido),
alimentada con un **perfil de lector**: el promedio de los embeddings de
contenido (misma fuente que la torre de item) de los libros que ese lector
puntuó en train (`build_user_content_profile`). Sin fallback de cold-start
de lector -- H2/H3 miden cold-start de ITEM, no de lector (decisión de
diseño ya en el plan), así que un lector nunca visto en train sigue sin
poder puntuarse, igual que antes.

**Resultado** (`train_tune`/`validation`, torre de item fija en la híbrida
`ambos`, evaluador arreglado):

| Torre de usuario | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| **Simple (solo ID, actual)** | **0.4020** | **0.3346** | **0.1218** | **0.2101** |
| Con contenido (perfil agregado) | 0.3776 | 0.3155 | 0.0897 | 0.2070 |

**Resultado negativo, parejo en las 4 métricas.** Lecturas posibles:
- El perfil agregado (promedio simple de todo el historial) diluye señal --
  un lector con historial diverso (varios géneros) termina con un vector
  "borroso" que no distingue mucho, a diferencia del embedding de ID que
  puede aprender preferencias arbitrarias vía entrenamiento.
- Bajarle la mitad del espacio al embedding de ID del lector (para hacerle
  lugar al MLP de contenido, mismo split 50/50 que la torre de item) le
  saca capacidad de representación pura sin compensarla con nada -- a
  diferencia del item, donde esa mitad SÍ resuelve un problema real
  (cold-start de item), acá no hay cold-start de lector que resolver: el
  contenido agregado no compra nada que el ID no compre ya para lectores
  conocidos, y sí les resta espacio.
- Confirma, con evidencia empírica, la decisión de diseño original del plan
  ("no hay features de lector -- cold-start de USUARIO no es el foco de
  H2/H3"): no es solo que no hacía falta, evaluado ahora, hacerlo **empeora**
  el modelo.

**Conclusión:** no se adopta -- la torre de usuario se queda simple (solo
ID), como estaba. Queda implementado y disponible (`use_user_content=True`)
por si en el futuro se quiere revisar con otro tipo de agregación (ej.
pooling atento en vez de promedio simple), pero no hay evidencia de que
valga la pena perseguirlo más para esta tesis.

## 2026-09-08 — Bug real en el evaluador: positivos cold-start favorecidos en el fallback de `rank_topk`

**Cómo se encontró:** al pedir Matt seguir probando combinaciones de torres,
se agregaron dos ablations nuevas al Two-Tower -- torre de item solo-ID
(`content_source=None`, sin contenido) y solo-contenido (`use_id=False`, sin
embedding de ID) -- para aislar cuánto aporta cada mitad de la arquitectura
(ver siguiente entrada). La torre solo-ID dio `hit_cold@10=0.0812` en
`train_tune`/`validation` -- el mismo número **exacto** que ya había salido
para Neural CF (ranking) en esa misma partición unos días antes. Dos modelos
distintos, arquitecturas distintas, dando el mismo valor hasta el cuarto
decimal no es casualidad -- es un piso determinístico del evaluador, no una
capacidad real de ningún modelo.

**La causa:** en [evaluator.py](src/evaluation/evaluator.py), `candidatos =
list(positivos.keys()) + list(negativos)` -- los positivos del usuario
siempre quedan PRIMERO en la lista, antes de los negativos. `rank_topk` en
CF/Neural CF/Two-Tower usa el mismo patrón: candidatos que el modelo puede
puntuar van ordenados por score, y los que no puede puntuar (item nunca
visto en train, o sin contenido en la fuente elegida) se agregan al final
**en su orden de entrada original** (`ranking + faltantes`, o `-np.inf` para
CF). Como el positivo siempre es el primer elemento de `candidatos`, cuando
es cold-start (no puntuable) termina **siempre primero** entre los no
puntuados -- no al azar. Si en esa fila hay menos de 10 candidatos que el
modelo sí pudo puntuar (`len(validos) < 10`, algo común en `train_tune`,
donde el catálogo "conocido" es más chico), el positivo cold-start entra al
top-10 **gratis**, sin que el modelo haya discriminado nada. No es
exclusivo del Two-Tower: CF y Neural CF comparten el mismo patrón de
fallback y estaban igual de expuestos.

**Impacto medido -- mucho más grande de lo esperado, no se limitaba a
`hitrate_cold`:** en `train_tune`/`validation`, NDCG@10 de la torre solo-ID
bajó de **0.6606 a 0.3450** al arreglar el bug (shuffle de `candidatos`
antes de llamar a `rank_topk`, rompiendo la correlación posición↔positivo) --
la métrica agregada estaba inflada casi al doble, porque `ndcg_at_k`/
`recall_at_k` truncan la misma lista sesgada, no solo `hitrate_cold`. Sobre
el split de test real (`train` completo → `test`, con mucha más cobertura de
catálogo que `train_tune`, así que el sesgo pesa menos ahí) el impacto es
mucho más chico pero real:

| | CF (antes) | CF (arreglado) | Two-Tower `ambos` (antes) | Two-Tower `ambos` (arreglado) |
|---|---|---|---|---|
| NDCG@10 | 0.5684 | 0.5620 | 0.5652 | 0.5575 |
| Recall@10 | 0.4470 | 0.4396 | 0.4652 | 0.4625 |
| Hit cold | 0.0024 | 0.0013 | 0.1046 | 0.1013 |
| Hit warm | 0.2984 | 0.2930 | 0.2661 | 0.2623 |

**Conclusión:** la historia cualitativa de H1/H2 no se invierte (CF sigue
cerca/arriba en NDCG, Two-Tower sigue ganando Recall y cold-start con
margen amplio) -- pero el bug SÍ contaminaba en algún grado prácticamente
todos los números de NDCG/Recall/hit_cold reportados hasta ahora con
`train_tune`/`validation` (todo el tuning de hiperparámetros de esta fase:
Neural CF, LR schedule, comparación de fuentes de contenido, ablations de
torres), y en menor medida los números finales de test ya citados en
`resultados.md`. Arreglado en la fuente (`evaluator.py`, un solo `rng.shuffle`)
así que corre automáticamente para cualquier evaluación futura.
**Pendiente, en curso:** re-correr la confirmación estadística de 10 seeds
de H1 y la tabla completa de los 5 modelos sobre test con el evaluador
arreglado -- esos son los números realmente definitivos para citar en la
tesis, los de arriba (con "antes"/"arreglado" en la misma fila) quedan
superados en cuanto terminen.

**Tabla completa de los 5 modelos sobre test, evaluador arreglado (seed=42,
config final de cada uno):**

| Modelo | RMSE | MAE | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|---|---|
| Popularidad | 2.2398 | 1.5864 | 0.3945 | 0.2812 | 0.0000 | 0.1981 |
| Content-based (resumen) | 2.2530 | 1.5819 | 0.1754 | 0.1181 | **0.1211** | 0.0676 |
| CF clásico | **2.2022** | **1.5267** | 0.5620 | 0.4396 | 0.0013 | **0.2930** |
| Neural CF (regresión) | 2.2454 | 1.5729 | -- | -- | -- | -- |
| Neural CF (ranking) | *(logit, no comparable)* | | 0.5037 | 0.3991 | 0.0013 | 0.2645 |
| Two-Tower (regresión) | *(pendiente re-tuneo con `ambos`)* | | -- | -- | -- | -- |
| **Two-Tower (ranking, `ambos`)** | -- | -- | 0.5575 | **0.4625** | 0.1013 | 0.2623 |

**Confirmación de que el fix está bien dirigido:** RMSE/MAE (Popularidad,
Content-based, Neural CF regresión) prácticamente no se mueven -- ese cálculo
no pasa por `rank_topk`, no lo toca el bug, como se esperaba. Popularidad
tampoco se mueve en NDCG/Recall (0.397→0.3945, coherente con el número
original de 2026-09-06) porque su `rank_topk` puntúa TODOS los candidatos
(promedio bayesiano global, sin bucket de "no puntuables") -- estructuralmente
inmune al bug. Los que sí se movían (CF, Neural CF, Two-Tower) son
justamente los que tienen `rank_topk` con fallback de candidatos no
puntuables -- el patrón de qué cambia y qué no confirma que el diagnóstico
era correcto.

**Content-based confirma H3 -- y con este número queda punta a punta con el
Two-Tower en cold-start, no atrás:** 12.1% de hit rate en cold-start, muy por
encima de CF/Neural CF/Popularidad (~0.1-0%) y levemente por encima del
propio Two-Tower (10.1%, un solo seed cada uno, diferencia chica, no hay
multi-seed para saber si es significativa). El trade-off de H3 (mejor cold,
mucho peor warm/agregado -- sigue último en NDCG/Recall) se sostiene igual
que antes; lo que cambia con el fix es que ya no queda claramente detrás del
Two-Tower en su propio punto fuerte.

## 2026-09-08 — H1 DEFINITIVO (evaluador arreglado): 10 seeds, `content_source=ambos` -- este es el número a citar

**Qué se hizo:** repetido el multi-seed de 10 seeds (`multiseed_two_tower_vs_cf.py`,
ya actualizado a `content_source=ambos` y al evaluador con el shuffle
arreglado) -- esta es la comparación **realmente definitiva** de H1, supera
tanto a la versión `criticas_texto` del 2026-09-07 como a la versión `ambos`
con el evaluador todavía con bug de más arriba.

**Resultado:**

| Métrica | CF (tuneado) | Two-Tower (`ambos`) | Wilcoxon (10 seed-means) | t-test pareado | Ganador |
|---|---|---|---|---|---|
| NDCG@10 | **0.5602 ± 0.0020** | 0.5568 ± 0.0059 | p=0.0488 | p=0.1041 | CF gana en 9/10 seeds, borderline (wilcoxon apenas <0.05, t-test no llega) |
| Recall@10 | 0.4390 ± 0.0017 | **0.4625 ± 0.0048** | p=0.00195 | p<0.000001 | **Two-Tower, 10/10 seeds, muy significativo** |

**Comparación con las dos versiones anteriores de H1** (mismo Two-Tower
`ambos`, para aislar el efecto del fix del evaluador):

| Versión | NDCG CF | NDCG TT | Wilcoxon (seed-means) | t-test | Seeds CF gana NDCG |
|---|---|---|---|---|---|
| `ambos`, evaluador con bug | 0.5690 ± 0.0025 | 0.5653 ± 0.0060 | p=0.084 | p=0.072 | 8/10 |
| `ambos`, evaluador arreglado (**definitivo**) | 0.5602 ± 0.0020 | 0.5568 ± 0.0059 | p=0.049 | p=0.104 | 9/10 |

El fix baja ambos NDCG en ~0.01-0.02 parejo (coherente con lo medido antes
sobre un solo seed) y el resultado de NDCG sigue siendo **borderline/mixto**
-- ni claramente significativo ni claramente ruido, los dos tests de
significancia no coinciden exactamente en el veredicto (Wilcoxon apenas
cruza 0.05, t-test no) -- no vale la pena forzar una lectura más categórica
que esa. Recall se mantiene sólido e inequívoco a favor del Two-Tower en
ambas versiones.

**Conclusión -- versión final de H1 para la tesis:** con la config correcta
(`content_source=ambos`) y el evaluador sin el bug de candidatos, **CF y
Two-Tower quedan prácticamente empatados en NDCG@10** (CF adelante en la
mayoría de los seeds pero sin significancia estadística consistente) **y
Two-Tower gana Recall@10 de forma clara e inequívoca**, sumado a su ventaja
estructural en cold-start (H2) que ningún otro modelo colaborativo puede
igualar. Esta sigue siendo una historia más fuerte que "CF gana NDCG,
Two-Tower gana Recall" (la versión del 2026-09-07) -- la honestidad
adicional es que la ventaja de NDCG de CF, si existe, es marginal y no
robusta entre tests, no la tajante "10/10 seeds, p=0.002" que se reportaba
originalmente con `criticas_texto` y el evaluador con bug. **Este es el
número definitivo a citar en el Capítulo 6**, reemplaza TODAS las versiones
anteriores de H1.

## 2026-09-08 — Two-Tower regresión re-tuneada con `content_source=ambos`

Igual que se hizo con ranking, se re-tuneó `l2`/`epochs` del objetivo
`regression` con `content_source=ambos` en vez de `criticas_texto`
(`train_tune`/`validation`):

| l2 | epochs | RMSE (validación) |
|---|---|---|
| 0.0001 | 10 | 1.8240 |
| 0.001 | 10 | 1.8194 |
| **0.01** | **10** | **1.8171** |
| 0.01 | 20 | 1.8373 |

`l2=0.01, epochs=10` gana (mismo punto que con `criticas_texto`, mejora el
RMSE de validación). Actualizado en
[two_tower_regression_final.yaml](configs/runs/two_tower_regression_final.yaml).

## 2026-09-08 — TABLA MAESTRA FINAL: los 7 modelos/objetivos, configs cerradas, evaluador arreglado (SUPERADA -- ver tabla maestra v2 al final del documento, la fila de Two-Tower ranking cambió con género+n_negativos=8)

**Esta es la tabla definitiva de la tesis** -- todos los modelos con su
config final (elegida solo por `train_tune`/`validation`, nunca por test),
evaluados una única vez sobre el test real (`train` completo ≤2024 →
reentrenar → `test` 2025+), con el evaluador ya sin el bug de candidatos
cold-start. Reemplaza cualquier tabla anterior de este documento.

| Modelo | RMSE | MAE | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|---|---|
| Popularidad | 2.2398 | 1.5864 | 0.3945 | 0.2812 | 0.0000 | 0.1981 |
| Content-based (resumen) | 2.2530 | 1.5819 | 0.1754 | 0.1181 | 0.1211 | 0.0676 |
| **CF clásico** | **2.2022** | **1.5267** | 0.5620 | 0.4396 | 0.0013 | **0.2930** |
| Neural CF (regresión) | 2.2428 | 1.5703 | *(no comparable)* | | | |
| Neural CF (ranking) | *(no comparable)* | | 0.5076 | 0.4035 | 0.0013 | 0.2673 |
| Two-Tower (regresión, `ambos`) | **2.2275** | 1.5468 | *(no comparable)* | | | |
| **Two-Tower (ranking, `ambos`)** | *(no comparable)* | | 0.5606 | **0.4637** | **0.1002** | 0.2626 |

*(RMSE/MAE solo tienen sentido para el objetivo `regression` de cada
modelo -- las filas de `ranking` devuelven un logit sin calibrar, no un
rating; y viceversa, NDCG/Recall/hit de un modelo entrenado para
`regression` miden ordenar por un score que no fue optimizado para eso, se
incluyen solo por completitud, no son el número a citar para esos casos.)*

**Resumen por hipótesis, con los números de esta tabla:**

- **H1 (Two-Tower vs CF, ranking):** ver entrada "H1 DEFINITIVO" más arriba
  (10 seeds) -- prácticamente empatados en NDCG (CF 0.5602 vs TT 0.5568, no
  robusto estadísticamente), Two-Tower gana Recall con claridad (0.4390 vs
  0.4625, muy significativo).
- **H2 (cold-start de item):** CF/Neural CF ~0.1% hit_cold (estructuralmente
  no pueden, piso de ruido) vs Two-Tower 10.0% -- la brecha más grande y
  consistente de toda la tesis, se sostiene en todas las versiones probadas.
- **H3 (content-based, mejor en cold peor en agregado):** confirmado. 12.1%
  hit_cold, el mejor de la tabla (incluso por encima del Two-Tower), pero
  último en NDCG/Recall agregado (0.18/0.12) -- el trade-off es real y
  extremo en este modelo.
- **H4 (críticas de texto como fuente de contenido):** confirmado
  indirectamente -- `content_source=ambos` (que incluye críticas) gana
  claramente sobre `resumen` solo en todas las comparaciones de esta fase
  (ver entrada "H1 reconfirmada con ambos" y "comparación justa de fuentes").
- **RMSE puro (objetivo regresión):** CF clásico gana (2.2022), seguido de
  Two-Tower (2.2275) -- mejor que la versión anterior con `criticas_texto`
  (2.2372) -- y después Neural CF (2.2428), Popularidad (2.2398, muy cerca)
  y Content-based (2.2530, el peor).
- **Combinaciones de torres del Two-Tower:** la híbrida (ID+contenido) es la
  mejor pero por margen chico sobre "solo contenido" -- la mayoría del
  rendimiento viene del contenido. Torre de usuario con contenido: resultado
  negativo, no se adopta.
- **Bug de evaluador corregido:** afectaba a todos los modelos con cobertura
  de catálogo incompleta (CF, Neural CF, Two-Tower parcialmente) -- la
  historia cualitativa de todas las hipótesis se sostiene igual, los números
  de esta tabla son los correctos y definitivos.

**Pendiente para cerrar del todo el capítulo de resultados:** decidir si
vale la pena regenerar `Informe_Resultados_Tesis.docx` con todos estos
números actualizados (por ahora, todo se sigue discutiendo por chat, según
lo pedido). El hybrid CF+content-based ya se implementó, ver entrada
siguiente.

## 2026-09-08 — Hibrido CF + Content-based: resultado negativo (linear blend no gana a CF solo)

**Qué se hizo:** implementado [hybrid.py](src/models/hybrid.py)
(`HybridRecommender`), combinación lineal `alpha*CF + (1-alpha)*content_based`
de las dos baselines clásicas, idea propuesta por Matt. Dos modos:
- `rank_mode="rating"`: usa `predict_rating` de ambos (CF vía SVD,
  content-based vía promedio ponderado por similaridad) -- ambos ya en
  escala 1-10, combinación directa sin normalizar.
- `rank_mode="als"`: usa el backend ALS de CF (el que realmente se reporta
  en el resto de la tesis para ranking -- SVD es más débil ahí, está
  pensado para RMSE) normalizado min-max por fila junto con el score de
  content-based, también normalizado. Más fiel al CF real.

**Dos bugs propios encontrados y corregidos en el camino** (mismo patrón
que el bug del evaluador, útil tenerlo presente como checklist a futuro):
1. La normalización min-max ponía los ítems "no puntuables" (cold-start
   para CF) en 0.0 -- el mismo valor que el ítem *peor puntuado pero válido*
   de esa fila (el mínimo de cada fila normaliza justo a 0), empatándolos y
   dejando el desempate al orden de armado de la lista. Corregido: los no
   puntuables van a -1, siempre por debajo de cualquier score normalizado
   real.
2. Para un lector sin ninguna interacción en train, mi código dejaba todos
   los candidatos en un empate a cero (reordenados por `argsort`, arbitrario)
   en vez de devolver la lista sin tocar como hace `cf_classic.rank_topk`
   (su convención establecida para "sin señal"). Corregido con el mismo
   fallback.

**Verificación:** con ambos bugs corregidos, el híbrido con `alpha=1.0`
(rank_mode="als") reproduce EXACTO el resultado de CF puro (NDCG=0.3974,
Recall=0.3089, hit_cold=0.0106 en `train_tune`/`validation`) -- confirma que
la implementación es correcta antes de confiar en los resultados intermedios.

**Sweep de alpha** (`rank_mode="als"`, `content_source="ambos"`,
`train_tune`/`validation`):

| alpha | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| 0.0 (content puro) | 0.0996 | 0.0735 | **0.0671** | 0.0534 |
| 0.3 | 0.2831 | 0.2141 | 0.0179 | 0.1716 |
| 0.5 | 0.3572 | 0.2590 | 0.0106 | 0.2104 |
| 0.7 | 0.3863 | 0.2896 | 0.0106 | 0.2311 |
| 0.9 | 0.3960 | 0.3049 | 0.0106 | 0.2389 |
| **1.0 (CF puro)** | **0.3974** | **0.3089** | 0.0106 | **0.2398** |

**Resultado: monótono, sin punto intermedio que gane.** A medida que sube
`alpha` (más peso a CF), NDCG/Recall/hit_warm mejoran sin parar hasta
`alpha=1.0` -- el óptimo es CF puro. `hit_cold` baja rápido y se planta en
0.0106 apenas `alpha≥0.5` (el mismo piso de ruido que ya establecimos para
CF/Neural CF puros, ver la entrada del bug del evaluador -- una vez que CF
domina lo suficiente, el aporte de contenido para cold-start queda
neutralizado). No hay ningún "mejor de los dos mundos": este blend lineal
simple no logra capturar cold-start SIN sacrificar ranking agregado. (El
modo `rank_mode="rating"`, con SVD en vez de ALS, da el mismo patrón
monótono pero con un techo más bajo, ver log `hibrido_alpha_sweep.log` --
SVD es un ranker más débil, no cambia la conclusión.)

**Conclusión, y por qué esto es un resultado interesante para la tesis (no
solo un "no funcionó"):** un score-fusion lineal de CF+content-based no
logra lo que sí logra el Two-Tower -- combinar señal colaborativa y de
contenido DE VERDAD, sin perder precisión de ranking a cambio de cold-start.
El Two-Tower aprende conjuntamente cómo pesar ID vs contenido por ítem
(interacción no lineal vía el MLP + `cs_drop`); el híbrido solo puede
promediar dos scores ya calculados por separado, sin que un modelo vea al
otro durante el entrenamiento. Esto es evidencia adicional (independiente de
H1/H2) de que la arquitectura conjunta del Two-Tower aporta algo que un
ensamble post-hoc de los baselines clásicos no puede igualar -- un
argumento más fuerte para la tesis que simplemente "el Two-Tower gana en
las métricas". No se recomienda usar este híbrido como baseline adicional
en la tabla maestra (no gana a CF solo en ningún punto), pero vale la pena
mencionarlo en el Cap. 6 como el experimento que corrobora esta conclusión.

## 2026-09-08 — Últimas dos combinaciones del Two-Tower: `n_negativos` y `género` como feature

Cerrando la ronda de "qué más se puede probar dentro del alcance" (pedido de
Matt), dos experimentos más sobre la config final (`content_source=ambos`,
`cs_drop=0.3`, `emb_dim=128`, `train_tune`/`validation`):

**1) `n_negativos`** (tamaño del muestreo negativo por positivo en la
pérdida BPR -- nunca se había tuneado, quedó fijo en 4 desde el arranque):

| n_negativos | NDCG@10 | Recall@10 | Hit cold | Hit warm | Tiempo |
|---|---|---|---|---|---|
| 2 | 0.4008 | 0.3336 | 0.1216 | 0.2073 | 235s |
| 4 (default) | 0.3997 | 0.3322 | 0.1160 | 0.2104 | 292s |
| **8** | **0.4047** | **0.3359** | **0.1233** | 0.2096 | 333s |
| 16 | 0.4050 | 0.3345 | 0.1160 | **0.2127** | **2693s (45 min!)** |

`n_negativos=8` gana en casi todo sobre el default, mejora real aunque
modesta. `16` no aporta nada más sobre `8` (empatados, incluso pierde en
hit_cold) pero tarda **8x más** (batches con matrices de contenido más
grandes) -- no vale la pena el costo. Se adopta `n_negativos=8` como nuevo
default.

**2) `genero` como feature explícita:** hasta ahora la torre de item solo
usaba ID + un embedding de texto libre, ignorando por completo el campo
estructural `genero` (19 categorías limpias, **0 nulos** dentro del universo
de 48.868 libros -- confirmado antes de implementar). Se agregó
`load_genero_onehot()` en [two_tower.py](src/models/two_tower.py): concatena
un one-hot de 19 dims al embedding de contenido elegido (`content_dim` pasa
de 1536 a 1555 con `ambos`), sin tocar nada más del pipeline (todo lo demás
opera sobre `content_embeddings.shape[1]` dinámicamente).

| use_genero | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| False (actual) | 0.4020 | 0.3346 | 0.1218 | 0.2101 |
| **True** | **0.4060** | **0.3373** | 0.1214 | 0.2108 |

Mejora real y pareja (NDCG/Recall/hit_warm suben, hit_cold prácticamente
igual, diferencia de ruido). Modesta pero consistente con la intuición: es
información nueva que antes se ignoraba del todo.

**Combinado (`n_negativos=8` + `use_genero=True`)** en `train_tune`/`validation`:
NDCG=0.4080, Recall=0.3388, Hit cold=0.1275, Hit warm=0.2109 -- gana en las
4 métricas simultáneamente sobre CADA mejora por separado (no solo sobre el
baseline), efecto genuinamente aditivo. Se adopta como config final
definitiva y se actualiza [two_tower_final.yaml](configs/runs/two_tower_final.yaml)
y `notebooks/multiseed_two_tower_vs_cf.py`.

**Confirmación sobre test real (única evaluación, seed=42):** NDCG=0.5650,
Recall=0.4695, Hit cold=0.1158, Hit warm=0.2619 -- mejora sobre la versión
sin género/n_negativos=8 (NDCG 0.5606→0.5650, Recall 0.4637→0.4695, Hit cold
0.1002→0.1158, salto grande ahí).

## 2026-09-09 — H1 VERSIÓN DEFINITIVA (config final con género + n_negativos=8): el Two-Tower gana NDCG Y Recall, ambos muy significativos (SUPERADA -- números con fuga temporal de críticas y sin exclusión de historial en los negativos; además la significancia en NDCG estaba sobre-afirmada, ver "Revisión crítica" y "Resultados post-fix" parte 3)

**Qué se hizo:** repetido el multi-seed de 10 seeds una última vez, ahora
con la config final definitiva del Two-Tower (`content_source=ambos`,
`use_genero=True`, `n_negativos=8`, resto igual) vs CF clásico. Esta
reemplaza TODAS las versiones anteriores de H1 -- es el número a citar en
la tesis.

**Resultado:**

| Métrica | CF (tuneado) | Two-Tower (config final) | Wilcoxon (10 seed-means) | t-test pareado | Ganador |
|---|---|---|---|---|---|
| NDCG@10 | 0.5602 ± 0.0020 | **0.5661 ± 0.0033** | p=0.00195 | p=0.00156 | **Two-Tower, 10/10 seeds, significativo** |
| Recall@10 | 0.4390 ± 0.0017 | **0.4691 ± 0.0037** | p=0.00195 | p<0.000001 | **Two-Tower, 10/10 seeds, muy significativo** |

**Este es un resultado cualitativamente distinto y mejor que todas las
versiones anteriores de H1:**
- 2026-09-07 (`criticas_texto`, evaluador con bug): CF ganaba NDCG
  claramente (10/10 seeds, p=0.002), Two-Tower ganaba Recall.
- 2026-09-08 (`ambos`, evaluador arreglado): empate borderline en NDCG (CF
  adelante en 9/10 seeds pero sin significancia robusta), Two-Tower ganaba
  Recall.
- **2026-09-09 (`ambos` + `genero` + `n_negativos=8`, evaluador arreglado):
  Two-Tower gana NDCG en 10/10 seeds, con significancia clara en ambos
  tests (Wilcoxon y t-test) -- y sigue ganando Recall con más margen que
  antes.**

**H1 se sostiene por completo, sin matices ni trade-offs que explicar:** el
Two-Tower gana en NDCG@10 Y en Recall@10 de forma estadísticamente robusta,
además de su ventaja estructural preexistente en cold-start (H2, ningún
modelo colaborativo puro puede igualarla). No hace falta la narrativa de
"trade-off equilibrado" de las versiones anteriores -- con la config
correctamente afinada (fuente de contenido sin sesgo de cobertura, género
como feature adicional, muestreo negativo bien calibrado), el Two-Tower es
sencillamente mejor que CF en las métricas de ranking que importan, y
además resuelve cold-start, algo que CF no puede hacer en absoluto. **Este
es el resultado final y definitivo de H1 para el Capítulo 6.**

## 2026-09-09 — TABLA MAESTRA v2 (SUPERADA por la v3 en "Resultados post-fix" parte 3 -- estos números tienen la fuga de críticas y el evaluador sin exclusión de historial): Two-Tower con config `ambos` + `género` + `n_negativos=8`

Actualiza la tabla maestra del 2026-09-08 -- única fila que cambia es
Two-Tower ranking (config final real, ver entradas de arriba). El resto de
los modelos no se retocó desde la tabla anterior.

| Modelo | RMSE | MAE | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|---|---|
| Popularidad | 2.2398 | 1.5864 | 0.3945 | 0.2812 | 0.0000 | 0.1981 |
| Content-based (resumen) | 2.2530 | 1.5819 | 0.1754 | 0.1181 | 0.1211 | 0.0676 |
| CF clásico | **2.2022** | **1.5267** | 0.5602 (10 seeds) | 0.4390 (10 seeds) | 0.0013 | **0.2930** |
| Neural CF (regresión) | 2.2428 | 1.5703 | *(no comparable)* | | | |
| Neural CF (ranking) | *(no comparable)* | | 0.5076 | 0.4035 | 0.0013 | 0.2673 |
| Two-Tower (regresión, `ambos`) | **2.2275** | 1.5468 | *(no comparable)* | | | |
| **Two-Tower (ranking, config final)** | *(no comparable)* | | **0.5661 (10 seeds)** | **0.4691 (10 seeds)** | **0.1158** | 0.2619 |

*(Las filas de CF/Two-Tower ranking muestran el promedio de 10 seeds, no un
solo seed=42, para que sea comparable directo con la sección "H1
DEFINITIVO" -- de ahí que difieran un poco de un run individual.)*

**Resumen final por hipótesis (reemplaza el resumen del 2026-09-08):**

- **H1 (Two-Tower vs CF, ranking): el Two-Tower gana en ambas métricas**,
  NDCG@10 (0.5661 vs 0.5602, 10/10 seeds, p=0.0016) y Recall@10 (0.4691 vs
  0.4390, 10/10 seeds, p<0.000001) -- ya no es un trade-off, es una victoria
  completa y estadísticamente robusta.
- **H2 (cold-start de item):** Two-Tower 11.6% vs CF/Neural CF ~0.1% -- la
  brecha más grande y consistente de toda la tesis, ahora con margen aún
  mayor gracias a género+n_negativos.
- **H3 (content-based, mejor en cold peor en agregado):** 12.1% hit_cold,
  todavía el mejor de la tabla, apenas por encima del Two-Tower (12.1% vs
  11.6%, diferencia mínima) pero último en NDCG/Recall agregado -- sigue
  siendo un trade-off extremo.
- **H4 (críticas de texto como fuente de contenido):** confirmado --
  `ambos` (incluye críticas) gana sobre `resumen` solo en todas las
  comparaciones.
- **RMSE puro:** CF gana (2.2022), Two-Tower segundo (2.2275, config con
  `ambos` pero todavía sin género -- no se re-tuneó regresión con género,
  ver "pendiente" abajo), después Neural CF (2.2428), Popularidad (2.2398)
  y Content-based (2.2530).
- **Combinaciones de arquitectura probadas a fondo:** fuente de contenido
  (resumen/críticas/ambos/fallback), `cs_drop`, `emb_dim`, torre de item
  (solo-ID/solo-contenido/híbrida), torre de usuario (simple/con
  contenido -- negativo), `n_negativos`, género como feature explícita, LR
  schedule, hard negative mining. Ganadora: `ambos` + ID+contenido híbrido +
  género + `n_negativos=8`.

**Pendiente, menor:** el objetivo `regression` del Two-Tower no se
re-tuneó con `género` (se quedó en la config `ambos` sin género) -- si se
quisiera, sería el mismo patrón que se usó para ranking, pero no se hizo
porque RMSE no es donde el Two-Tower compite (CF gana ahí de todas formas,
y ranking es la métrica central de H1). El hybrid CF+content-based no se
incluye en esta tabla porque no gana a CF en ningún punto (ver entrada
anterior) -- se documenta como experimento de corroboración, no como
baseline.

## 2026-09-09 — Revisión crítica de código y metodología (pedida por Matt): hallazgos

**Qué se revisó:** código de los modelos finales línea por línea
(`two_tower.py`, `cf_classic.py`, `content_based.py`, `neural_cf.py`,
`popularity.py`, `hybrid.py`, `evaluator.py`, `metrics.py`, `splitting.py`,
`build_universe`), verificando contra la librería instalada y contra los
datos reales, no de memoria. Y la metodología de todas las pruebas.

**Lo que está bien (verificado, no asumido):**
- Split temporal limpio: 1 solo par (lector, libro) compartido entre train y
  test de 18.419 (0,01%), cero duplicados, fechas disjuntas
  (train 2008→2024-12-31, test 2025-01-01→2026-06-17).
- `RemoveAccidentalHits(logits, labels, candidate_ids)` y
  `HardNegativeMining(logits, labels)`: orden de argumentos correcto
  (inspeccionado en `keras_rs` 0.2.1). La loss BPR está bien armada
  (columna 0 = positivo, `PairwiseLogisticLoss(labels, scores)`).
- `cs_drop` y `get_cold_start_emb` son consistentes (mismo `proj` con la
  mitad de ID en cero). Pesos de Keras seedeados en el Two-Tower. ALS
  reproducible corrida a corrida (verificado). Evaluador con el shuffle de
  candidatos. Métricas correctas (NDCG graduado con IDCG sobre los positivos
  del usuario). Tuning solo con `train_tune`/`validation`, test una sola vez,
  mismo evaluador para todos, multi-seed pareado.

**Hallazgos, por severidad:**

1. **[ALTA] Fuga temporal vía los embeddings de críticas.** `criticas.parquet`
   contiene reseñas de TODO el período (se scrapeó en 2026), y
   `build_criticas_embeddings_cache` promedia todas las críticas de cada
   libro sin filtro de fecha (la fecha de las críticas es relativa, "hace N
   años", inutilizable). Resultado medido: **4.047 de las 18.419 filas de test
   (22%) tienen una crítica escrita por ESE lector sobre ESE libro** metida
   en el embedding del libro; 2.840 de los 9.517 libros de test están
   afectados, y en el 45% de ellos el libro tiene ≤2 críticas en total, o
   sea que la reseña del propio usuario de test ES (o domina) el vector de
   contenido del ítem que después se puntúa para ese usuario. Afecta a todo
   lo que use críticas: `criticas_texto`, `ambos`, `criticas_con_fallback`
   -- es decir, la config final del Two-Tower, H4, las comparaciones de
   fuentes de contenido y el ablation de críticas de `content_based.py`. NO
   afecta a `resumen` (texto editorial estático), CF, Neural CF ni
   Popularidad. Dirección esperable del sesgo: a favor del Two-Tower, y
   sobre todo en cold-start (libros con 1-2 críticas), justo el segmento
   donde el Two-Tower gana por más. **La magnitud real no se sabe hasta
   rehacerlo.** Fix limpio: reconstruir `embeddings_criticas.npy` usando
   solo críticas cuyo par (lector, libro) está en train (≤2024) -- sobreviven
   95.915 de 105.401 críticas (91%) y 23.864 de 25.519 libros -- y re-correr:
   comparación de fuentes (validación), evaluación final de test y el
   multi-seed de H1. Costo: re-encodear ~96k críticas en CPU (~1-1,5 h) más
   las corridas.

2. **[MEDIA, de reporte] H1 en NDCG está sobre-afirmada en la entrada
   "H1 VERSIÓN DEFINITIVA".** El Wilcoxon por usuario NO es significativo en
   NINGUNO de los 10 seeds (0/10, p entre 0,30 y 0,74); la "significancia"
   citada sale solo de los tests entre medias de seed (t-test/Wilcoxon sobre
   10 valores), que miden consistencia frente a la aleatoriedad de
   entrenamiento sobre los MISMOS 884 usuarios de test, no generalización a
   usuarios nuevos. Y para Recall el test por usuario directamente no se
   calculó (el script solo lo hace para NDCG). Lectura honesta: "el
   Two-Tower supera a CF en NDCG por ~0,006 de forma consistente entre seeds,
   pero la diferencia por usuario está dentro del ruido; en Recall la
   ventaja es grande (+0,03) y muy probablemente robusta, aunque falta el
   test por usuario". Hay que corregir esa redacción (y la de la tabla
   maestra v2) y agregar el Wilcoxon por usuario de Recall al script.

3. **[BAJA] Los negativos de evaluación pueden incluir libros que el
   usuario ya leyó en train.** `evaluate()` excluye solo los positivos de
   test del pool, no el historial de train del usuario. Medido con el seed
   real: 291 de 88.400 negativos (0,33%), 199 de 884 usuarios (22,5%) con al
   menos uno. Un modelo que memoriza (CF/Two-Tower/Neural CF) rankea alto un
   libro ya leído y pierde a lo sumo 1 lugar del top-10 en esos usuarios;
   efecto chico y simétrico entre CF y Two-Tower, no cambia la dirección de
   H1. La práctica estándar es excluirlos; fix de dos líneas en el
   evaluador.

4. **[BAJA] `neural_cf.py` no seedea los pesos de Keras** (solo el muestreo
   de negativos con numpy) -- el mismo bug que ya se arregló en el Two-Tower
   el 2026-09-07. Sus números de un solo seed no son reproducibles corrida a
   corrida. Fix: `keras.utils.set_random_seed(self.seed)` al inicio de
   `fit()`.

5. **[Nota] Negativos de entrenamiento uniformes sin excluir los otros
   positivos del usuario** (`RemoveAccidentalHits` solo cubre el positivo de
   esa fila). Simplificación estándar en BPR; ruido de etiqueta leve.

6. **[Nota] Escala del one-hot de género:** vale 1,0 contra componentes de
   texto de norma unitaria (~±0,04 cada una) -- el primer `Dense` lo
   absorbe, no es un bug, pero conviene mencionarlo. Y el objetivo
   `regression` del Two-Tower no se re-tuneó con género (ya anotado).

7. **[Nota] 884 usuarios en test:** poder estadístico limitado para los
   tests por usuario; conviene decirlo explícito en el Cap. 6.

**Decisión de Matt ("solucionemos todo"):** se hacen los 4 fixes.

## 2026-09-09 — Fixes de la revisión crítica aplicados (código); números en la entrada siguiente

**1) Fuga temporal de críticas -- diseño del fix:** la misma fuga aplica al
tuning (las críticas de pares de 2023-24 entraban en los embeddings usados
para elegir hiperparámetros con `validation`), así que hacen falta DOS
agregados por libro, no uno. Para no encodear dos veces (~1 h 40 min en CPU
cada vez, 1.647 batches a ~3,6 s), `build_criticas_embeddings_cache()` en
[content_based.py](src/models/content_based.py) ahora encodea cada crítica
una sola vez y cachea el embedding individual
(`embeddings_criticas_por_critica.npy` + índice con id_critica/id_lector/
id_libro), y después agrega por libro bajo cada filtro de pares:
- `embeddings_criticas.npy` ← pares (lector, libro) en `train` (≤2024) →
  para evaluar sobre test. Sobreviven 95.915/105.401 críticas (91%),
  23.864/25.519 libros.
- `embeddings_criticas_tune.npy` ← pares en `train_tune` (≤2022) → para
  elegir hiperparámetros con `validation`.
Los embeddings viejos (con fuga) quedan resguardados como
`embeddings_criticas_TODAS_con_fuga.*` para poder cuantificar el efecto.
`load_content(content_source, criticas_variant="final"|"tune")` elige el
archivo; el parámetro se cablea en `TwoTowerRecommender`,
`ContentBasedRecommender`, `HybridRecommender` y `experiment.py`
(`criticas_variant` en el yaml). **Regla operativa de acá en adelante:
cualquier corrida sobre `train_tune`/`validation` usa
`criticas_variant="tune"`; sobre `train`/`test`, `"final"`.**

**2) Reporte de H1:** `multiseed_two_tower_vs_cf.py` ahora calcula el
Wilcoxon por usuario también para Recall y guarda hit_cold/hit_warm por
seed (`multiseed_two_tower_vs_cf_v3_leakfix.csv`). La redacción de la
entrada "H1 VERSIÓN DEFINITIVA" y de la tabla maestra v2 se corrige cuando
salgan los números nuevos (quedan marcadas como provisorias).

**3) Negativos ya leídos:** `evaluate(..., train=train)` excluye del pool de
negativos el historial de train del lector (y deriva `train_libros` si no
se pasa). Actualizados `experiment.py` y el script multi-seed; las corridas
ad-hoc pasan `train=` explícitamente de acá en adelante.

**4) Neural CF:** `keras.utils.set_random_seed(self.seed)` al inicio de
`fit()`.

**Pendiente (cuando termine el encodeo):** (a) comparación de fuentes de
contenido en validación con `criticas_variant="tune"` (¿sigue ganando
`ambos`?), (b) confirmar config final del Two-Tower, (c) tabla maestra v3
completa con evaluador corregido y críticas sin fuga, (d) multi-seed v3
de H1, (e) ablation de críticas de `content_based` (H4) sin fuga.

## 2026-09-09 — Resultados post-fix (parte 1): la fuga de críticas explicaba casi todo el aporte de las críticas

El re-encodeo tardó 49 min (2.937 s). Agregados: `train` → 95.915 críticas,
23.864 libros; `train_tune` → 86.988 críticas, 21.706 libros.

**Atribución limpia del efecto de la fuga** (Two-Tower `ambos`, config
base, `train_tune`/`validation`, MISMO evaluador corregido en ambas filas,
lo único que cambia son los embeddings de críticas):

| Embeddings de críticas | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| Con fuga (todas las críticas) | 0.4071 | 0.3345 | **0.1231** | 0.2111 |
| Sin fuga (pares en train_tune) | 0.3799 | 0.2973 | **0.0167** | 0.2303 |

La fuga sola valía +0,027 de NDCG, +0,037 de Recall y **7x en cold-start**
(0,123 → 0,017). O sea: prácticamente toda la ventaja en cold-start que
veníamos atribuyendo a las críticas era la reseña del propio usuario de test
metida en el vector del libro. Hay además una razón estructural por la que
las críticas no PUEDEN ayudar en cold-start bajo el protocolo correcto: un
libro sin interacciones en train no tiene, por definición, críticas de
pares en train → su mitad de críticas en `ambos` es exactamente cero, y el
modelo, que aprendió a apoyarse en esa mitad para los ítems calientes, los
puntúa peor que `resumen` solo (que sí cubre a todos por igual).

**Fuentes de contenido del Two-Tower SIN fuga** (`criticas_variant="tune"`,
config base, evaluador corregido) -- primeras 3 filas, las 2 con
género+n_negativos=8 en la parte 2:

| content_source | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| **resumen** | **0.3834** | **0.3058** | **0.0830** | 0.2122 |
| ambos | 0.3799 | 0.2973 | 0.0167 | **0.2303** |
| criticas_con_fallback | 0.3775 | 0.2947 | 0.0189 | 0.2278 |

`resumen` pasa a ganar en NDCG, Recall y por mucho en cold-start. Las
críticas solo aportan algo en warm (+0,018 de hit_warm), a costa de todo lo
demás.

**H4 en Content-based, sin fuga** (validación, evaluador corregido):

| content_source | RMSE | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|---|
| **resumen** | **1.8801** | **0.1325** | **0.0983** | 0.0821 | **0.0672** |
| criticas_texto | 1.9091 | 0.1090 | 0.0929 | 0.0589 | 0.0597 |
| ambos | 1.8815 | 0.1208 | 0.0900 | 0.0863 | 0.0586 |
| criticas_con_fallback | 1.8829 | 0.1108 | 0.0870 | **0.0949** | 0.0464 |

Mismo patrón: `resumen` es la mejor fuente en agregado; las críticas solas
son la peor. **Conclusión para H4: en su forma fuerte ("los embeddings de
críticas de lectores mejoran la recomendación como fuente de contenido") NO
se sostiene** una vez que se cierra la fuga -- ni en el Two-Tower ni en
Content-based. Lo que sí se sostiene es lo de la validación de H4 del
2026-08-31 (el texto de las críticas tiene señal, correlación
sentimiento↔rating 0,56); el problema es que esa señal, usada como
representación del ÍTEM, no está disponible justo donde más haría falta
(ítems fríos) y en los calientes no supera al resumen editorial. Es un
resultado honesto y publicable: la hipótesis del director se testea y se
rechaza con evidencia clara, y el mecanismo de por qué está identificado.

**Tabla maestra v3, filas de baselines** (test, evaluador corregido con
exclusión del historial, críticas sin fuga donde aplica):

| Modelo | RMSE | MAE | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|---|---|
| Popularidad | 2.2398 | 1.5864 | 0.3926 | 0.2794 | 0.0000 | 0.1981 |
| Content-based (resumen) | 2.2530 | 1.5819 | 0.1734 | 0.1206 | 0.1167 | 0.0682 |
| CF clásico | 2.2022 | 1.5267 | **0.5740** | 0.4430 | 0.0013 | **0.2963** |
| Neural CF (regresión) | 2.2456 | 1.5741 | -- | -- | -- | -- |
| Neural CF (ranking) | -- | -- | 0.5144 | 0.4068 | 0.0013 | 0.2691 |

Nota: excluir del pool los libros ya leídos SUBE a los modelos que
memorizan (CF: NDCG 0,5620 → 0,5740; Neural CF ranking 0,5076 → 0,5144),
como era esperable -- ya no se los penaliza por "recomendar" algo que el
usuario ya leyó. La vara para el Two-Tower es más alta que antes. Las filas
del Two-Tower van en la parte 2, con la fuente de contenido ya decidida.

## 2026-09-09 — Resultados post-fix (parte 2): config final del Two-Tower pasa a `resumen`

**Las dos configs decisivas** (validación, sin fuga, evaluador corregido,
ambas con género + `n_negativos=8`, `cs_drop=0.3`, `emb_dim=128`):

| content_source (+género, nneg=8) | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| **resumen** | **0.3929** | **0.3122** | **0.1010** | 0.2109 |
| ambos | 0.3850 | 0.3041 | 0.0218 | **0.2324** |

`resumen` gana en NDCG, Recall y por 5x en cold-start; `ambos` solo retiene
ventaja en warm (+0,02). Género + `n_negativos=8` siguen sumando también
sobre `resumen` (0,3834 → 0,3929 de NDCG respecto de la config base), así
que esa parte del tuning anterior se sostiene.

**Config final definitiva del Two-Tower (ranking):** `content_source=resumen`,
`use_genero=True`, `n_negativos=8`, `cs_drop=0.3`, `emb_dim=128`, `epochs=5`,
`criticas_variant="final"` (irrelevante con `resumen`, pero explícito).
Actualizados [two_tower_final.yaml](configs/runs/two_tower_final.yaml) y
`notebooks/multiseed_two_tower_vs_cf.py`. Multi-seed v3 y regresión
re-tuneada con `resumen`: en la parte 3.

**Lectura para la tesis:** el Two-Tower final NO usa críticas. La
contribución de H4 queda como resultado negativo bien fundamentado (ver
parte 1), no como parte del modelo propuesto. Esto simplifica la historia:
el Two-Tower usa el resumen editorial (disponible para el 100% del
universo, incluidos los fríos) + género + ID.

**Regresión re-tuneada con `resumen`** (validación, sin fuga, l2 × epochs,
con y sin género):

| género | l2 | epochs | RMSE (val) | MAE (val) |
|---|---|---|---|---|
| No | 0.001 | 10 | 1.8562 | 1.3453 |
| No | 0.01 | 10 | 1.8547 | 1.3455 |
| No | 0.01 | 20 | 1.8622 | 1.3646 |
| **Sí** | **0.001** | **10** | **1.8491** | 1.3435 |
| Sí | 0.01 | 10 | 1.8506 | **1.3422** |
| Sí | 0.01 | 20 | 1.8658 | 1.3659 |

Gana `género=True, l2=0.001, epochs=10` (RMSE, la métrica principal).
Actualizado [two_tower_regression_final.yaml](configs/runs/two_tower_regression_final.yaml).

**Única evaluación sobre test:** RMSE=**2.2583**, MAE=1.5703 (cold 2.4140 /
warm 2.2049). Peor que el número anterior con `ambos` con fuga (2.2275) y
que el de `criticas_texto` con fuga (2.2372): parte de la "buena" RMSE del
Two-Tower en regresión también era la fuga. Con este número el Two-Tower
queda **último** en RMSE puro (CF 2.2022 < Popularidad 2.2398 < Neural CF
2.2456 < Content-based 2.2530 < Two-Tower 2.2583) -- coherente con la
tensión RMSE-vs-ranking ya documentada (producto punto sin bias term); el
Two-Tower no es un modelo de predicción de rating y no hay que venderlo
como tal en la tesis.

**Híbrido CF+Content-based, confirmación sin fuga** (`resumen`,
`rank_mode="als"`, validación, evaluador corregido): alpha=0.5 → NDCG
0.3608; alpha=0.9 → 0.4018; alpha=1.0 (CF puro) → **0.4043**; hit_cold
clavado en 0.0106 en los tres. Misma conclusión que con fuga, más limpia:
el blend lineal no gana a CF solo en ningún punto. La entrada del híbrido
del 2026-09-08 sigue siendo válida en su conclusión; sus números
específicos quedan superados por estos.

**Ablation de torres v2, sin fuga** (`resumen`, +género donde hay
contenido, `n_negativos=8`, validación, evaluador corregido):

| Torre | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| Solo ID (item) | 0.3536 | 0.2673 | 0.0106 | **0.2168** |
| Solo contenido (item, +género) | 0.2771 | 0.2232 | **0.1105** | 0.1500 |
| **Híbrida ID+contenido (+género) -- FINAL** | **0.3926** | **0.3152** | 0.1042 | 0.2108 |
| Híbrida + torre de usuario con contenido | 0.3771 | 0.3021 | 0.0739 | 0.2109 |

**Esto cambia la lectura del ablation del 2026-09-08** (que decía "el
contenido carga casi todo el rendimiento, el ID aporta un extra chico"):
esa conclusión era la fuga. Sin ella, ninguna de las dos mitades sola se
acerca a la híbrida -- solo-contenido pierde 0,115 de NDCG y solo-ID
pierde 0,039 y todo el cold-start. La complementariedad es real y grande:
**el ID aporta la precisión de ranking en ítems calientes, el contenido
aporta el cold-start (0,11 vs 0,01), y la combinación es la única que
tiene las dos cosas.** Ese es el argumento arquitectónico del Two-Tower
bien fundamentado. La torre de usuario con contenido sigue siendo un
resultado negativo (-0,016 de NDCG, -0,03 de hit_cold), conclusión del
2026-09-08 confirmada.

## 2026-09-09 — Resultados post-fix (parte 3): H1 v3 DEFINITIVA y TABLA MAESTRA v3 -- estos son los números de la tesis

**H1, multi-seed v3** (10 seeds, `multiseed_two_tower_vs_cf.py`, config
final `resumen`+género+`n_negativos=8`, críticas sin fuga (irrelevante con
`resumen`), evaluador corregido con exclusión de historial, test real,
CSV `multiseed_two_tower_vs_cf_v3_leakfix.csv`). Se reportan DOS niveles de
test, como pedía la revisión crítica: el Wilcoxon **por usuario** dentro de
cada seed (884 usuarios pareados -- el que habla de la diferencia real
entre modelos) y los tests **entre medias de seed** (10 valores pareados --
solo miden consistencia frente a la aleatoriedad de entrenamiento):

| Métrica | CF (tuneado) | Two-Tower (final) | Δ TT−CF | Seeds que gana TT | Wilcoxon por usuario, seeds con p<0.05 | t-test / Wilcoxon entre seed-means |
|---|---|---|---|---|---|---|
| NDCG@10 | **0.5706 ± 0.0032** | 0.5608 ± 0.0027 | −0.0097 | 0/10 | **10/10 a favor de CF** (p entre 1e-4 y 0.02) | p=3e-5 / p=0.002 |
| Recall@10 | 0.4419 ± 0.0024 | **0.4531 ± 0.0040** | +0.0112 | 10/10 | **0/10** (p entre 0.08 y 0.95) | p=2e-6 / p=0.002 |
| Hit cold | 0.0014 ± 0.0004 | **0.1175 ± 0.0021** | **+0.1161** | 10/10 | (no calculado por usuario; 84x) | p=2e-17 / p=0.002 |
| Hit warm | **0.2955 ± 0.0009** | 0.2611 ± 0.0012 | −0.0344 | 0/10 | -- | p=7e-15 / p=0.002 |

**Lectura honesta, sin sobre-afirmar:**
- **NDCG@10: CF gana, y es robusto en los dos niveles** (10/10 seeds con
  Wilcoxon por usuario significativo, y entre seeds). La diferencia es
  chica en valor absoluto (~0,01, 1,7%) pero consistente.
- **Recall@10: el Two-Tower está adelante en los 10 seeds (+0,011, 2,5%),
  pero por usuario NO es significativo en ningún seed.** El t-test entre
  seed-means (p=2e-6) mide solo que el signo es estable frente a la
  aleatoriedad de entrenamiento, no que la ventaja se distinga del ruido
  entre usuarios. Hay que reportarlo como "ventaja pequeña y consistente,
  no significativa a nivel de usuario".
- **Cold-start (H2): la diferencia real y enorme.** 11,8% vs 0,14% de hit
  rate en libros sin interacciones en train -- 84 veces, 10/10 seeds, y
  ahora SIN la fuga que antes inflaba esta métrica. CF/Neural CF
  estructuralmente no pueden; el Two-Tower sí, gracias al contenido
  (`resumen` + género).
- **Warm: CF gana claro** (+0,034 de hit_warm). Es el precio de la
  arquitectura: la mitad de contenido de la torre de item le quita
  capacidad de memorización en ítems calientes.

**Conclusión de H1 para la tesis (versión final):** el Two-Tower NO supera
a CF en precisión de ranking agregado -- CF gana NDCG de forma robusta y
la ventaja del Two-Tower en Recall es marginal. Lo que el Two-Tower aporta
es **cold-start**: con precisión agregada comparable (−1,7% de NDCG,
+2,5% de Recall), cubre un segmento (24,7% de las filas de test son
ítems fríos, ver "Fix metodológico" del 2026-09-07) donde CF tiene
literalmente 0%. Esta es la historia del 2026-09-07 ("trade-off honesto"),
no la del 2026-09-09-mañana ("gana en todo") -- esa segunda era la fuga.
**H1 se sostiene parcialmente; H2 se sostiene con mucha fuerza; H3 se
sostiene; H4 se rechaza.**

**TABLA MAESTRA v3 (definitiva)** -- todos los modelos, config final elegida
solo con `train_tune`/`validation` (críticas variante `tune` donde aplique),
test usado una sola vez, evaluador corregido (shuffle de candidatos +
exclusión del historial del lector), críticas sin fuga. Filas de ranking
de CF y Two-Tower = promedio de 10 seeds; el resto, seed=42:

| Modelo | RMSE | MAE | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|---|---|
| Popularidad | 2.2398 | 1.5864 | 0.3926 | 0.2794 | 0.0000 | 0.1981 |
| Content-based (resumen) | 2.2530 | 1.5819 | 0.1734 | 0.1206 | 0.1167 | 0.0682 |
| **CF clásico** | **2.2022** | **1.5267** | **0.5706** | 0.4419 | 0.0014 | **0.2955** |
| Neural CF (regresión) | 2.2456 | 1.5741 | -- | -- | -- | -- |
| Neural CF (ranking) | -- | -- | 0.5144 | 0.4068 | 0.0013 | 0.2691 |
| Two-Tower (regresión, resumen+género) | 2.2583 | 1.5703 | -- | -- | -- | -- |
| **Two-Tower (ranking, resumen+género+nneg8)** | -- | -- | 0.5608 | **0.4531** | **0.1175** | 0.2611 |

*(RMSE/MAE solo para `regression`; NDCG/Recall/hit solo para `ranking`.)*

**Resumen final por hipótesis:**
- **H1 (Two-Tower vs CF, ranking): parcial.** CF gana NDCG (robusto);
  Two-Tower gana Recall por poco (no significativo por usuario). Precisión
  agregada comparable.
- **H2 (cold-start de ítem): confirmada con fuerza.** 11,8% vs 0,1%,
  84x, 10/10 seeds, sin fuga.
- **H3 (content-based: mejor en cold, peor en agregado): confirmada.**
  Content-based 11,7% de hit_cold (a la par del Two-Tower), pero último en
  NDCG/Recall.
- **H4 (críticas de lectores como fuente de contenido): rechazada.** Su
  aparente aporte era una fuga temporal (parte 1); sin fuga, `resumen`
  gana en Two-Tower y en Content-based, y las críticas no pueden cubrir
  ítems fríos por construcción. El modelo final no las usa.
- **RMSE:** CF gana; el Two-Tower queda último (2.2583) -- no es un
  modelo de predicción de rating.
- **Arquitectura (ablation v2):** ID y contenido son complementarios de
  verdad (ninguna mitad sola se acerca a la híbrida); torre de usuario con
  contenido, hard negatives, LR schedule e híbrido lineal CF+CB: negativos.

**Qué cambió respecto de la tabla v2 y por qué** (para el Cap. 6 / para
explicarle al director): dos correcciones metodológicas, ambas
encontradas en la revisión del 2026-09-09: (a) reseñas posteriores al
split dentro de las features de contenido, que inflaban al Two-Tower
(sobre todo en cold-start, 7x) y sostenían H4; (b) libros ya leídos dentro
de los negativos de evaluación, que penalizaban a los modelos que
memorizan (CF subió de 0.5620 a 0.5706). Con las dos corregidas, la
ventaja "en todo" del Two-Tower desaparece y queda el trade-off real:
precisión comparable + cold-start.

## 2026-09-09 — Aportes nuevos (fuera del plan original), (a): la curva de cruce CF vs Two-Tower

**Por qué:** hasta acá la segmentación era binaria (cold = 0 interacciones
vs warm = ≥1), que es demasiado gruesa: esconde *dónde* exactamente CF pasa
a ser mejor. Se midió hit@10 por cantidad de interacciones del libro en
train, con CF y Two-Tower evaluados sobre **exactamente los mismos sets de
candidatos** (se precomputan una vez y se les pasan a los dos modelos, así
la comparación es pareada ítem a ítem). Config final de cada uno, test real,
evaluador corregido.

| Interacciones en train | n (filas de test) | CF | Two-Tower | Gana |
|---|---|---|---|---|
| 0 | 4.543 (24,7%) | 0.0013 | **0.1182** | **TT, 91x** |
| 1 | 1.279 (6,9%) | 0.0047 | **0.0102** | TT, 2,2x |
| 2 | 877 (4,8%) | 0.0091 | **0.0137** | TT, 1,5x |
| 3-5 | 1.717 (9,3%) | 0.0262 | **0.0303** | TT, 1,2x |
| 6-20 | 3.258 (17,7%) | **0.1378** | 0.1246 | CF |
| 21-100 | 3.842 (20,9%) | **0.4250** | 0.3509 | CF |
| 100+ | 2.903 (15,8%) | **0.6786** | 0.6190 | CF |

**El cruce está limpio entre 5 y 6 interacciones**, y la ventaja de cada
modelo crece monótonamente al alejarse de ahí en su dirección. Esta sola
figura explica toda la tesis mejor que cualquier métrica agregada: no hay
un modelo mejor, hay dos regímenes. El Two-Tower domina el régimen de
evidencia colaborativa escasa (0-5 interacciones = **45,7% de las filas de
test**), CF domina el de evidencia abundante (54,3%). Las métricas
agregadas (NDCG@10 global) promedian los dos regímenes y por eso dan una
diferencia chica y poco informativa.

**Consecuencia directa:** el umbral operativo para conmutar entre modelos
es 5 interacciones, y el conteo de interacciones en train se conoce en
tiempo de inferencia (no es información de test) -- o sea que un router es
desplegable. Ver entrada (b).

## 2026-09-09 — Aportes nuevos, (b): `autor` como embedding en la torre de item -- la mejora más grande de toda la sesión

**Por qué:** la torre de item usaba ID + texto (+ género one-hot), y dejaba
sin usar el resto de la metadata estructural. `autor` tiene **100% de
cobertura** en el universo y 21.048 valores únicos (one-hot inviable ->
embedding aprendido). El número que motivó implementarlo: **el 61,3% de las
filas cold-start de test son de un autor que YA aparece en train** -- o sea,
un libro nunca visto puede heredar el embedding aprendido de su autor a
partir de los otros libros de esa persona. `editorial` (2.745 únicos) y
`anio_edicion` quedan disponibles para probar después.

**Decisión de diseño (importante para el Cap. 6):** el embedding de autor
**no pasa por `cs_drop`**. `cs_drop` apaga el embedding de ID durante
entrenamiento para simular un ítem frío y forzar al modelo a apoyarse en lo
demás; el autor de un libro nuevo *sí se conoce*, así que dejarlo vivo
mientras se apaga el ID es exactamente lo que le enseña al modelo a usar el
autor como sustituto del ID cuando el ítem es frío. El índice 0 = autor
desconocido se fuerza a cero para que no meta un vector sin entrenar.

**Resultado** (validación, `resumen`, sin fuga, evaluador corregido,
`n_negativos=8`):

| Config | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| base (género) | 0.3926 | 0.3152 | 0.1042 | **0.2108** |
| **género + autor** | 0.4116 | **0.3313** | **0.1397** | 0.2077 |
| solo autor | **0.4119** | 0.3268 | 0.1339 | 0.2089 |

**+0,019 de NDCG y +34% relativo en cold-start** (0,1042 → 0,1397) -- cinco
veces el aporte de género (+0,004). Género y autor casi se solapan en NDCG
(0,4116 vs 0,4119, ruido), pero mantenerlos juntos gana en Recall (+0,0045)
y en cold-start (+0,006), así que la config final los lleva a los dos.

**Lo relevante para H1:** con autor, el Two-Tower llega a **0,4116 de NDCG
en validación contra 0,4043 de CF** -- lo pasa. Es la primera vez que el
Two-Tower le gana a CF en NDCG con metodología limpia (las veces anteriores
era la fuga). Falta confirmarlo sobre test con multi-seed antes de
afirmarlo: validación y test son ventanas distintas y CF podría comportarse
distinto ahí.

**Verificación de que no es otra fuga:** el embedding de autor se aprende
únicamente de interacciones de train sobre *otros* libros del mismo autor;
`autor_idx` se construye solo con autores de `libros_train`; la metadata de
autor es estática (viene del scraping del libro, no de las interacciones).
No hay información de test involucrada.

## 2026-09-09 — Aportes nuevos, (c): Router cold/warm -- el cierre constructivo de la tesis

**La idea:** la curva de cruce muestra que no hay un modelo mejor sino dos
regímenes. Entonces el sistema no tiene que elegir *un* modelo: puede
puntuar cada candidato con el modelo que gana en SU segmento. Implementado
en [router.py](src/models/router.py) (`RouterRecommender`): Two-Tower si el
libro tiene ≤ `umbral` interacciones en train, CF si tiene más. Los dos
rankings se vuelven comparables vía **rango percentil dentro del set de
candidatos** (más robusto que min-max: no lo mueve un outlier y es
invariante a transformaciones monótonas, que es lo único que importa para
ordenar). El umbral no es información de test -- el conteo de interacciones
en train se conoce en inferencia, el router es desplegable.

**Resultado (validación, evaluador corregido, Two-Tower con autor):**

| Modelo | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| CF solo | 0.4043 | 0.3104 | 0.0106 | **0.2430** |
| Two-Tower (+autor) solo | 0.4116 | 0.3327 | **0.1430** | 0.2074 |
| Router switch umbral=0 | 0.4221 | 0.3347 | 0.1112 | 0.2210 |
| Router switch umbral=5 | 0.4229 | 0.3371 | 0.1124 | 0.2207 |
| **Router switch umbral=10** | **0.4243** | **0.3396** | 0.1135 | 0.2207 |
| *CONTROL: fusión peso_cf=0.3* | *0.3997* | *0.3122* | *0.0111* | *0.2420* |
| *CONTROL: fusión peso_cf=0.5* | *0.4029* | *0.3111* | *0.0106* | *0.2426* |
| *CONTROL: fusión peso_cf=0.7* | *0.4045* | *0.3100* | *0.0106* | *0.2438* |

**El control es la parte importante.** Como el barrido de umbral resultó
muy plano, había que descartar que la ganancia fuera simplemente "ensamblar
dos rankings" en vez de "conmutar por segmento". Se agregó el modo
`fusion`: mismo promedio de percentiles pero SIN mirar el segmento.
Resultado: **la fusión no le gana a CF en ningún peso** (0.3997-0.4045 vs
0.4043), mientras que la conmutación llega a 0.4243. La razón se ve en
`hit_cold`: al promediar, un ítem frío recibe (percentil malo de CF +
percentil bueno del TT)/2 y queda debajo de los calientes -- el promedio
destruye justamente lo que el Two-Tower aporta. La conmutación preserva el
juicio del Two-Tower donde ese juicio es el bueno.

Sumado al híbrido lineal de `hybrid.py` (que tampoco le ganaba a CF), ya
son **dos formas de ensamblado que fracasan y una de conmutación que
funciona**, todas medidas con el mismo protocolo. Eso es un aporte
metodológico concreto: en un trade-off cold/warm como este, la combinación
tiene que ser *consciente del segmento*; promediar scores no alcanza.

**Números del router vs cada modelo solo** (umbral=10): +0.020 de NDCG
sobre CF (+4,9%) y +0.013 sobre el Two-Tower; +0.029 y +0.007 de Recall; y
en cold-start 0.0106 → 0.1135 (**10,7x** sobre CF). Lo único donde no gana
es `hit_warm`, donde CF solo sigue arriba (0.2430 vs 0.2207) -- coherente,
porque el router le cede a Two-Tower parte del rango donde CF todavía era
competitivo.

**Barrido completo del umbral** (validación): 0 → 0.4221, 5 → 0.4229,
**10 → 0.4243**, 15 → 0.4223, 20 → 0.4219, 30 → 0.4223, 50 → 0.4198. Muy
plano entre 0 y 30, cae recién en 50. Se fija **umbral=10** como default.
Nota interesante: el óptimo del router (10) está por encima del cruce ítem
a ítem de la curva de hit@10 (entre 5 y 6) -- conviene cederle al Two-Tower
un poco más de rango del que gana ítem a ítem, porque además de acertar más
en el segmento frío, ordena mejor *dentro* de él. Que el óptimo sea tan
plano es bueno para la tesis: el aporte no depende de calibrar finamente un
hiperparámetro.

**Por qué esto importa para la tesis:** convierte el resultado de H1 de
"el modelo propuesto no gana en agregado" a "el modelo propuesto es el
componente que le falta a CF para cubrir el 45,7% del catálogo donde la
evidencia colaborativa es escasa, y el sistema combinado supera a los dos".
Es la conclusión constructiva y honesta, y sale de la evidencia, no de
forzar el resultado.

## 2026-09-09 — H1 v4: con `autor`, el Two-Tower SUPERA a CF (esta vez sin fuga)

Multi-seed de 10 seeds sobre test, config final del Two-Tower
(`resumen` + género + **autor** + `n_negativos=8`), evaluador corregido,
críticas sin fuga (irrelevantes con `resumen`). CSV:
`multiseed_two_tower_vs_cf_v4_autor.csv`.

| Métrica | CF | Two-Tower (+autor) | Δ | Seeds gana TT | Wilcoxon POR USUARIO | t-test entre seeds |
|---|---|---|---|---|---|---|
| NDCG@10 | 0.5706 ± 0.0032 | **0.5829 ± 0.0037** | **+0.0123** | **10/10** | 0/10 (p 0.15-0.93) | p=6e-6 |
| Recall@10 | 0.4419 ± 0.0024 | **0.4716 ± 0.0031** | **+0.0298** | **10/10** | **10/10** (p 1e-5 a 3e-4) | p=1e-9 |
| Hit cold | 0.0014 ± 0.0004 | **0.1508 ± 0.0027** | **108x** | 10/10 | -- | p=5e-17 |
| Hit warm | **0.2955 ± 0.0009** | 0.2594 ± 0.0012 | −0.0361 | 0/10 | -- | p=5e-14 |

**Comparación con v3 (misma metodología, sin `autor`):** NDCG del Two-Tower
0.5608 → **0.5829** (+0.022) y hit_cold 0.1175 → **0.1508** (+28%). El
único cambio entre v3 y v4 es el embedding de autor.

**Lectura honesta (los dos niveles de test, sin sobre-afirmar):**
- **NDCG@10:** el Two-Tower queda arriba en **los 10 seeds** (+0.0123), y
  entre seeds es muy significativo -- pero **el Wilcoxon por usuario no da
  significativo en ningún seed** (p entre 0.15 y 0.93). O sea: ventaja
  consistente y reproducible, pero chica frente a la varianza entre
  usuarios. Reportar como "supera a CF de forma consistente, con una
  diferencia pequeña a nivel usuario".
- **Recall@10:** acá sí es contundente en los dos niveles -- 10/10 seeds y
  **Wilcoxon por usuario significativo en 10/10** (p ≤ 3e-4). Esta es la
  métrica donde la ventaja del Two-Tower está sólidamente establecida.
- **Cold-start:** 108x. No hay discusión.
- **Warm:** CF sigue ganando, es el costo de la arquitectura.

**H1 pasa de "parcial" a sostenida en lo esencial:** con la config final, el
Two-Tower **supera a CF en NDCG y en Recall** (esta última con
significancia por usuario), además de la ventaja estructural en cold-start.
La reserva honesta es que la ventaja en NDCG, aunque presente en 10/10
seeds, no se distingue del ruido usuario a usuario. **Esta entrada
reemplaza la versión v3 y todas las anteriores de H1.** A diferencia de la
versión del 2026-09-09-mañana (que también decía "gana en todo" pero se caía
con la fuga), acá la mejora viene de una feature legítima -- `autor`,
metadata estática, embedding aprendido solo de interacciones de train sobre
otros libros del mismo autor.

## 2026-09-09 — El Router sobre TEST: el resultado más fuerte de la tesis

5 seeds sobre test (42,1,2,3,4), los tres modelos entrenados y evaluados
**pareados dentro de cada seed** (mismos candidatos, mismo evaluador), con
Wilcoxon **por usuario** del router contra cada baseline. CSV:
`router_vs_ambos_5seeds.csv`.

| Modelo | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|
| CF clásico | 0.5706 | 0.4419 | 0.0014 | **0.2955** |
| Two-Tower (+autor) | 0.5829 | 0.4716 | **0.1508** | 0.2594 |
| **Router (umbral=10)** | **0.6038 ± 0.0031** | **0.4804 ± 0.0025** | 0.1224 | 0.2736 |

**Significancia (Wilcoxon pareado POR USUARIO, el test estricto):**

| Comparación | NDCG: seeds ganados / con p<0.05 | Recall: seeds ganados / con p<0.05 |
|---|---|---|
| Router vs CF | 5/5 / **5/5** (p ≈ 1e-12 a 1e-15) | 5/5 / **5/5** (p < 1e-15) |
| Router vs Two-Tower | 5/5 / **5/5** (p ≈ 2e-7 a 1.6e-4) | 5/5 / **5/5** (p 0.002-0.029) |

**Esto es lo más sólido que tiene la tesis.** Es el **único** resultado que
supera a las dos baselines con significancia a nivel usuario: el Two-Tower
solo gana NDCG en 10/10 seeds pero sin significancia por usuario (p 0.15-0.93),
mientras que el router la tiene contra CF *y* contra el propio Two-Tower, en
las dos métricas, en todos los seeds.

El router queda además en el medio en las métricas segmentadas (hit_cold
0.1224, entre el 0.0014 de CF y el 0.1508 del Two-Tower; hit_warm 0.2736,
entre 0.2594 y 0.2955) -- exactamente el comportamiento esperado: cede un
poco en cada extremo y gana en el agregado, que es lo que importa cuando el
sistema tiene que rankear un catálogo mixto.

**Conclusión para el Capítulo 6:** el aporte de la tesis no es "el
Two-Tower le gana a CF" (eso es cierto pero flojo: +0.012 de NDCG sin
significancia por usuario). El aporte es: **CF y el Two-Tower son
complementarios de forma medible y explotable, y un router de conmutación
por segmento -- con un umbral de 10 interacciones, elegido en validación --
supera a ambos de forma estadísticamente robusta.** Y está el resultado
negativo controlado que lo respalda: promediar los scores de los dos
modelos (fusión) NO funciona; hay que conmutar.

## 2026-09-09 — Aportes nuevos, (d): ranking FULL-CATALOG -- invierte H1 y blinda al Router

**Por qué se hizo:** toda la evaluación de la tesis usa 100 negativos
sampleados por usuario (decisión de costo, plan sección 6). Hay literatura
conocida (Krichene & Rendle, KDD 2020, *"On Sampled Metrics for Item
Recommendation"*) mostrando que las métricas con negativos sampleados
pueden **invertir el orden de los modelos** respecto del catálogo completo.
Como la diferencia CF vs Two-Tower era chica (+0.012 de NDCG), era un
riesgo real y la crítica más probable de un jurado. Se rankeó el **universo
entero** (48.868 ítems menos lo ya leído por cada lector), sin sampleo.
Costo: ~7 min para los 884 usuarios × 3 modelos.

| Protocolo | CF | Two-Tower (+autor) | Router |
|---|---|---|---|
| 100 negativos sampleados (NDCG@10) | 0.5706 | **0.5829** | **0.6038** |
| **Catálogo completo (NDCG@10)** | **0.0277** | 0.0183 | **0.0306** |
| Catálogo completo (Recall@10) | 0.0201 | 0.0112 | **0.0213** |

Wilcoxon **por usuario** sobre catálogo completo: TT vs CF p=0.011
(**a favor de CF**), Router vs CF p=3.3e-4, Router vs TT p=1.5e-4 (ambos a
favor del Router).

**El hallazgo:** el orden de CF y Two-Tower **se invierte** al cambiar de
protocolo. Con 100 negativos al azar el Two-Tower gana; contra el catálogo
completo gana CF, y de forma significativa. La explicación es coherente con
el mecanismo: con negativos sampleados uniformemente, casi todos son libros
oscuros y "fáciles" de descartar, y ahí el scoring por contenido del
Two-Tower luce bien; contra el catálogo entero tiene que competir también
contra los ítems populares que CF ordena muy bien, y su masa de score se
reparte entre muchos libros plausibles-pero-equivocados. (La caída absoluta
de 0.58 a 0.03 es esperable y no significa nada por sí sola: acertar 1-2
ítems entre 48.868 es muchísimo más difícil que entre 101.)

**Consecuencias para la tesis, en orden de importancia:**
1. **H1 hay que reportarla como dependiente del protocolo.** No es honesto
   decir "el Two-Tower supera a CF" a secas: lo supera con negativos
   sampleados y pierde contra el catálogo completo. Los dos modelos están
   cerca y el orden lo decide el protocolo de evaluación. **Esto hay que
   decirlo explícitamente en el Cap. 6**, con las dos tablas.
2. **El Router es robusto al protocolo.** Gana bajo los dos, con
   significancia por usuario en ambos. Es la única conclusión de la tesis
   que no depende de cómo se evalúe -- lo que la convierte, con más razón,
   en el aporte central.
3. Es un aporte metodológico propio: replicamos, en un dataset nuevo y
   propio, el fenómeno que reporta Krichene & Rendle, con un caso concreto
   donde la inversión cambiaría la conclusión de una tesis.

**Nota de alcance:** el full-catalog se corrió con seed=42 (un solo seed)
por costo. Los p-valores son por usuario (884 usuarios pareados), que es el
test que importa; si se quiere, se puede repetir con más seeds, pero la
inversión CF/TT es de un tamaño (0.0277 vs 0.0183, +51% relativo) que no se
explica por varianza de entrenamiento (±0.003 entre seeds en el protocolo
sampleado).

## 2026-09-09 — Aportes nuevos, (e): métricas beyond-accuracy -- el Two-Tower gana una dimensión que NDCG no ve

**Por qué:** toda la tesis mide precisión (NDCG/Recall/hit). Un RS que solo
optimiza precisión puede ser inútil en la práctica si recomienda siempre los
mismos 500 libros. Es un hueco estándar en tesis de RS. Se midió sobre el
**catálogo completo** (recomendar top-10 de 48.868, que es donde estas
métricas tienen sentido; con 100 negativos la cobertura está acotada
artificialmente):

- **Cobertura de catálogo:** % de libros distintos que el modelo llega a
  recomendarle a alguien.
- **Gini:** concentración de las recomendaciones (1 = todo a los mismos
  ítems, 0 = perfectamente repartido).
- **Novedad:** auto-información media, −log₂(popularidad) de lo recomendado
  (más alto = ítems menos populares).
- **Diversidad intra-lista:** 1 − coseno medio entre pares del top-10, sobre
  los embeddings de `resumen`.

| Modelo | Cobertura | Gini | Novedad | Diversidad |
|---|---|---|---|---|
| Popularidad | 0.07% | 1.000 | 11.19 | 0.6171 |
| CF clásico | 1.01% | 0.997 | **9.65** (lo más popular) | 0.6305 |
| **Two-Tower (+autor)** | **4.22%** | **0.982** | **11.79** | 0.6110 |
| Router | 1.39% | 0.997 | 10.04 | **0.6313** |

**El Two-Tower cubre 4,2x más catálogo que CF** (4,22% vs 1,01%), tiene el
Gini más bajo (menos concentrado) y la novedad más alta (11,79 vs 9,65 de
CF: 2,1 bits ≈ recomienda ítems ~4x menos populares). CF es el modelo que
más se apoya en los best-sellers -- coherente con que gane precisión y con
que pierda todo en cold-start.

**Esto completa la historia y le da sentido al full-catalog:** el Two-Tower
reparte su masa de score sobre muchos más ítems. Eso le cuesta precisión
contra el catálogo entero (entrada (d)) pero es exactamente lo que se busca
para descubrimiento de long-tail y aprovechamiento del catálogo -- un
objetivo legítimo y habitual en sistemas reales, que NDCG@10 no mide. El
Router, además, mejora la cobertura de CF (1,39% vs 1,01%) y tiene la
diversidad intra-lista más alta, sin resignar precisión.

**Para el Cap. 6:** el trade-off completo no es "precisión vs cold-start"
sino **"precisión concentrada (CF) vs cobertura, novedad y cold-start
(Two-Tower)"**, y el Router permite quedarse con precisión de CF mejorando
las tres. La diversidad intra-lista es la única de las cuatro que no
discrimina (0.61-0.63 en todos): vale reportarla igual, como control.

## 2026-09-09 — TABLA MAESTRA v4 (definitiva) y estado final de las hipótesis

Reemplaza la v3. Todo con: config final elegida solo en
`train_tune`/`validation`, test usado una vez, evaluador corregido (shuffle
de candidatos + exclusión del historial), críticas sin fuga. Filas de
ranking de CF/Two-Tower = 10 seeds; Router = 5 seeds; el resto seed=42.

| Modelo | RMSE | NDCG@10 | Recall@10 | Hit cold | Hit warm | Cobertura |
|---|---|---|---|---|---|---|
| Popularidad | 2.2398 | 0.3926 | 0.2794 | 0.0000 | 0.1981 | 0.07% |
| Content-based (resumen) | 2.2530 | 0.1734 | 0.1206 | 0.1167 | 0.0682 | -- |
| CF clásico | **2.2022** | 0.5706 | 0.4419 | 0.0014 | **0.2955** | 1.01% |
| Neural CF (regresión) | 2.2456 | -- | -- | -- | -- | -- |
| Neural CF (ranking) | -- | 0.5144 | 0.4068 | 0.0013 | 0.2691 | -- |
| Two-Tower (regresión) | 2.2583 | -- | -- | -- | -- | -- |
| Two-Tower (ranking, final) | -- | 0.5829 | 0.4716 | **0.1508** | 0.2594 | **4.22%** |
| **ROUTER (umbral=10)** | -- | **0.6038** | **0.4804** | 0.1224 | 0.2736 | 1.39% |

Config final del Two-Tower: `content_source=resumen`, `use_genero=True`,
**`use_autor=True`**, `n_negativos=8`, `cs_drop=0.3`, `emb_dim=128`,
`epochs=5`. Router: Two-Tower para libros con ≤10 interacciones en train,
CF para el resto, fusión por rango percentil.

**Estado final de las hipótesis:**
- **H1 (Two-Tower vs CF): sostenida con la reserva del protocolo.** Con
  negativos sampleados el Two-Tower supera a CF en NDCG (10/10 seeds,
  +0.012, sin significancia por usuario) y en Recall (10/10 seeds, **con**
  significancia por usuario); **contra el catálogo completo el orden se
  invierte y gana CF** (p=0.011). Están cerca y el protocolo decide.
- **H2 (cold-start): confirmada, es el resultado más grande de la tesis.**
  0.1508 vs 0.0014 = **108x**, 10/10 seeds, sin fuga.
- **H3 (content-based mejor en cold, peor en agregado): confirmada.**
- **H4 (críticas de lectores como contenido): rechazada.** Su aporte
  aparente era una fuga temporal; sin fuga, `resumen` gana. El modelo final
  no usa críticas.
- **APORTE PRINCIPAL (fuera del plan original): el Router.** Único
  resultado que supera a las dos baselines con **significancia por usuario
  en todos los seeds y bajo los dos protocolos de evaluación** (sampleado y
  full-catalog). NDCG 0.6038 vs 0.5706 (CF) y 0.5829 (Two-Tower).

**Aportes metodológicos de la tesis (no estaban en el plan):**
1. Dos bugs de evaluación encontrados y cuantificados, cada uno de los
   cuales invertía una conclusión principal: el sesgo de orden de
   candidatos y la **fuga temporal de reseñas** (esta última es un problema
   **general** de cualquier RS que use contenido generado por usuarios --
   la reseña del propio usuario termina dentro del vector del ítem que se
   le recomienda).
2. La inversión CF/Two-Tower entre protocolo sampleado y full-catalog
   (replica de Krichene & Rendle en un dataset propio).
3. Dos formas de ensamblado que fracasan (blend lineal de scores, fusión
   de percentiles) frente a una conmutación por segmento que funciona.

## 2026-09-09 — Segunda revisión de código (post-aportes nuevos): validaciones y hallazgos

Matt pidió revisar de nuevo el código buscando fugas o errores, ahora que
se agregó bastante (`use_autor`, `router.py`, el parámetro `train=` del
evaluador, el cableado de `criticas_variant`). Las mejoras grandes son
justo donde se esconden las fugas, así que el foco fue `autor` (la mayor
ganancia) y el router (el resultado principal).

**1. `autor` -- VALIDADO con test de permutación.** La prueba decisiva:
entrenar exactamente el mismo modelo pero con la columna `autor` permutada
al azar entre libros (misma cantidad de parámetros, misma capacidad, señal
destruida). Si la ganancia viniera de capacidad extra y no de la identidad
del autor, sobreviviría a la permutación.

| Config (validación) | NDCG@10 | Recall@10 | Hit cold |
|---|---|---|---|
| sin autor (baseline) | 0.3926 | 0.3152 | 0.1042 |
| **autor REAL** | **0.4116** | **0.3313** | **0.1397** |
| autor PERMUTADO (control) | 0.3930 | 0.3161 | 0.0902 |

**La ganancia desaparece por completo con la permutación** (0.3930 vs
0.3926 del baseline: idénticos). Con autores al azar el cold-start incluso
baja por debajo del baseline (0.0902 vs 0.1042), como corresponde a meter
ruido. Queda probado que la mejora viene de la identidad del autor, no de
la arquitectura ni de parámetros extra. **Sin evidencia de fuga:** el
embedding se aprende solo de interacciones de train sobre *otros* libros
del mismo autor, `autor_idx` se arma solo con autores de `libros_train`, y
`autor` es metadata estática del scraping del libro.

**1b. `autor` -- mecanismo confirmado, y aparece un COSTO que hay que
reportar.** Si el mecanismo es "un libro frío hereda el embedding de su
autor", la mejora tiene que concentrarse exactamente en los libros fríos
cuyo autor está en train, y ser nula en los calientes. Segmentando las
filas de test (hit@10, Two-Tower con y sin autor, train completo):

| Segmento | n | sin autor | con autor | Δ |
|---|---|---|---|---|
| Cold, **autor EN train** | 2.787 | 0.1274 | **0.2146** | **+0.0872 (+68%)** |
| Cold, autor NO visto | 1.756 | 0.1036 | 0.0564 | **−0.0473** |
| Warm (control) | 13.876 | 0.2615 | 0.2599 | −0.0015 (nulo) |

El mecanismo queda demostrado: **todo el efecto está donde la hipótesis lo
predice** (+68% en libros fríos de autor conocido), es **nulo en el control
warm**, y -- el matiz nuevo -- es **negativo en los libros fríos de autor
desconocido** (−0.047). Tiene sentido y hay que decirlo: al aprender a
apoyarse en el autor, el modelo castiga relativamente a los libros que no
tienen esa señal (reciben vector de autor en cero). O sea que la feature no
es gratis: **mejora mucho el cold-start del 61,3% de libros fríos con autor
conocido y empeora el del 38,7% restante**, con saldo neto claramente
positivo (0.1182 → 0.1534 en el agregado cold). Una posible mejora futura,
no probada: aplicar dropout también al embedding de autor durante
entrenamiento (análogo a `cs_drop`) para que el modelo no se vuelva
dependiente de él.

**2. Router -- lógica verificada en un caso sintético.** Con dos modelos de
juguete que rankean al revés uno del otro y dos ítems fríos: el router
devuelve `[D, A, C, B]` -- D primero (frío, el que el Two-Tower pone
primero) y A segundo (caliente, el que CF pone primero). Es exactamente el
comportamiento diseñado. También se eliminó una función `_percentil()`
muerta que había quedado sin uso.

**3. HALLAZGO -- hueco de cobertura en los embeddings de `resumen` (menor y
conservador).** 267 libros del universo (0,55%) no tienen embedding de
`resumen` y por lo tanto son **invisibles para el Two-Tower** (caen al
fondo de su ranking). Afecta 480 filas de test (2,61%), de las cuales
**431 son cold-start**. Causa: el caché de embeddings quedó desactualizado
-- `embeddings_resumen.npy` es de las 14:50 del 2026-09-07 y
`libros.parquet`/`universo.parquet` de las 15:01 del mismo día; esos 267
libros tienen `resumen` válido hoy pero no existían cuando se generó el
caché. **Dirección del sesgo: en contra del Two-Tower.** Son ~9,5% de las
filas cold de test convertidas en fallo automático para él, así que su
ventaja en cold-start (0.1508 vs 0.0014) está, si acaso,
**subestimada**. Es el mismo tipo de bug que la fuga de críticas pero 40
veces más chico y con el signo opuesto. Se puede corregir regenerando el
caché (~40 min) y re-corriendo, pero como no infla ningún resultado, se
documenta y queda a decisión.

**4. HALLAZGO -- el universo de candidatos se definió con evidencia
posterior al split.** `build_universe()` = libros con `resumen` Y al menos
una interacción **en toda la tabla `interacciones`**, que incluye las
20.636 filas de 2025/26 excluidas de train. Consecuencia: los 2.819 libros
del universo sin interacciones en train (5,8%) entraron ahí **exactamente
porque alguien los leyó después del corte**; el 23,0% de las filas de test
son de libros en esa situación. **No infla los resultados** -- el universo
solo determina de dónde se samplean los NEGATIVOS (los positivos de test se
agregan siempre a los candidatos), y meter como negativos libros que
"alguien terminó leyendo" hace la tarea algo más difícil, no más fácil; y
además CF los manda al fondo mientras el Two-Tower los puntúa, o sea que si
favorece a alguien es a CF. Es una decisión de limpieza de datos estándar
en la literatura (filtrar ítems por interacciones mínimas sobre todo el
dataset), aplicada igual a todos los modelos, **pero hay que enunciarla
explícitamente en el Cap. 6** como parte del protocolo, porque un jurado
puede señalar que el catálogo no es el que existía en el momento de
predecir.

**5. CONSISTENCIA DE DATASETS entre todos los modelos (pedido de Matt) --
verificada.**

*Splits:* `train` (461.512) es **partición exacta** de `train_tune`
(430.072, ≤2022) + `validation` (31.440, 2023-24): unión completa,
intersección vacía. `train ∩ test = 0`. Rangos temporales disjuntos y
correctos (train 2008-02-24→2024-12-31, test 2025-01-01→2026-06-17).
Universo sin `id_libro` duplicados.

*Frescura de los datos:* todos los parquets de datos son del 2026-09-07
(preprocessing 15:01, splits 15:33), o sea **anteriores a todas las
corridas de resultados** -- ninguna comparación mezcla versiones distintas
de los datos. El único archivo regenerado después fue
`embeddings_criticas*` (2026-09-09 01:21, el fix de fuga), y las corridas
que lo usan son todas posteriores. Los logs que alimentan la tabla maestra
v4 son todos posteriores a los cambios de código correspondientes.

*Test de regresión del refactor:* el RMSE del Two-Tower en regresión se
había calculado con el código **anterior** a `use_autor`. Se recalculó con
el código actual: **2.2583 / 1.5703, idéntico hasta el último decimal** --
confirma que agregar el camino de autor no alteró en nada el camino sin
autor.

*Chequeo cruzado de protocolo:* CF con seed=42 da NDCG **0.5740** tanto en
`tabla_maestra_v3_baselines.log` (corrida suelta) como en el seed 42 del
multi-seed v4 -- misma cifra desde dos scripts distintos, o sea que
comparten datos, universo, evaluador y protocolo.

*Asimetría de datos de entrenamiento (chica y conservadora):* el Two-Tower
es el único modelo que **filtra `train`** a interacciones de libros con
embedding (`train[train.id_libro.isin(content_libro_idx)]`), mientras CF /
Neural CF / Popularidad entrenan sobre todo. Medido: entrena con **457.191
de 461.512 filas (99,06%)**, pierde 2.149 libros de los cuales **solo 57
son candidatos** del universo (los otros 2.092 no son candidatos, da igual
perderlos), y 5 lectores de 10.675. Impacto práctico despreciable y en
contra del Two-Tower. Vale enunciarlo en el Cap. 6 junto con el hueco de
cobertura del punto 3, que tiene la misma causa.

**6. Detalles menores encontrados (no afectan resultados):**
- `content_based._scores()` asigna `media_global` (valor MEDIO, ~7.5) a los
  candidatos sin embedding, en vez de mandarlos al fondo. Es el mismo tipo
  de problema que ya corregimos en otros lados ("sin señal" debería rankear
  por debajo de "señal negativa", no en el medio), pero acá solo alcanza a
  los 267 libros del caché desactualizado, así que el efecto es
  despreciable. Si se regenera el caché desaparece solo.
- `ContentBasedRecommender.fit()` no limpia `lector_libros`/`lector_ratings`
  antes de poblarlos: llamar `fit()` dos veces sobre la misma instancia
  dejaría lectores viejos. No se da en ningún uso actual (siempre se crea
  instancia nueva), es una fragilidad latente.

**7. Verificado sin problemas:** orden de argumentos de `keras_rs`;
consistencia dimensional de `ContentItemTower` con autor (concat
half+half+quarter → `proj`); masking del índice 0 (autor desconocido);
`autor_idx_por_libro_train[item_ids_matrix]` correctamente indexado;
`_precompute_embeddings` pasa el autor tanto a los ítems calientes como a
los fríos (que es el punto); exclusión del historial en el evaluador;
ausencia de duplicados en los candidatos; y las métricas de las entradas
(d) y (e) (NDCG/Recall truncados a k, Gini con ceros del catálogo, novedad
con `max(pop,1)`, diversidad sobre embeddings normalizados).

## 2026-09-09 — Fix del caché + PROTOCOLO COMÚN: mismo dataset para todos los modelos

**Decisión de Matt:** "habría que arreglar todo. Y si el Two-Tower está en
desventaja, ¿por qué no ponerle lo mismo a los otros modelos?" -- las dos
cosas son correctas y se aplicaron.

**1) Caché de `resumen` regenerado** (48.943 resúmenes, 44 min; verificado
antes que ninguno estuviera vacío, para no repetir el problema de
embeddings degenerados del 2026-09-07). Resultado: **libros del universo sin
embedding 267 → 0**. El Two-Tower ahora puntúa el **100% del catálogo de
candidatos**; desaparecen las 480 filas de test (431 cold) que eran fallo
automático suyo. Copia del viejo en `embeddings_resumen_VIEJO_stale.*`.

**2) La asimetría de datos SÍ importaba (poco, pero sistemáticamente a favor
de los otros modelos).** Medido entrenando los modelos no-contenido con el
mismo filtro que sufría el Two-Tower:

| Modelo | train completo | train filtrado (= el del Two-Tower) | Δ |
|---|---|---|---|
| CF | 0.5740 | 0.5702 | −0.0038 |
| Neural CF (ranking) | 0.5144 | 0.5127 | −0.0017 |
| Popularidad | 0.3926 | 0.3869 | −0.0057 |

Chico pero real, y siempre en la misma dirección: los colaborativos se
beneficiaban de interacciones sobre libros que el Two-Tower ni siquiera
puede representar.

**3) PROTOCOLO COMÚN (de acá en adelante, para todo).** El estudio se
restringe a los **48.943 libros con resumen editorial**, que es el universo
de ítems que *todos* los modelos comparados pueden representar. Se generaron
`train_comun`, `test_comun`, `train_tune_comun`, `validation_comun`:

| Split | original | común | % |
|---|---|---|---|
| train | 461.512 | 457.290 | 99,09% |
| test | 18.419 | 17.867 | 97,00% |
| train_tune | 430.072 | 426.455 | 99,16% |
| validation | 31.440 | 30.835 | 98,08% |

Verificado: todos los libros de `train_comun`/`test_comun` tienen embedding;
los 2.092 libros de train que quedan afuera **no son candidatos del
universo** (sin resumen, nunca aparecen en evaluación); la fracción
cold-start de test baja de 24,7% a 23,8% y quedan 878 usuarios (de 884).
**Ningún modelo tiene ahora acceso a datos que otro no tenga**, y el
catálogo de entrenamiento coincide con el de evaluación.

Es una restricción de alcance, uniforme y declarada de antemano; en el
Cap. 6 se enuncia como *"se evalúa sobre el subconjunto del catálogo donde
todos los modelos comparados son aplicables"*. Los números con `train`
completo quedan arriba como nota al pie y muestran que la elección no
cambia ninguna conclusión (mueve ≤0.006 de NDCG).

**4) BUG ENCONTRADO al re-correr: Content-based tenía inflado su
cold-start.** Al pasar al protocolo común, `hitrate@10_cold` de
Content-based cayó de 0.1167 a **0.0659** (−44%). Investigado: en
`_scores()`, los candidatos que el modelo NO puede puntuar (sin embedding)
recibían `media_global` (~7.5, un valor **medio**) en vez de ir al fondo, y
como los candidatos sí puntuados suelen quedar por debajo de la media, los
no puntuables entraban al top-10 casi gratis. Medido sobre el test
original, separando por si el libro tenía embedding:

| Libros | n | hit@10 de Content-based |
|---|---|---|
| CON embedding (sí los puntúa) | 17.867 | 0.0614 |
| **SIN embedding (no los puede puntuar)** | 552 | **0.4855** |

**8x más acierto en los libros que no podía puntuar** -- artefacto puro, el
mismo patrón que el bug del evaluador y el de `_minmax_por_fila` del router.
Corregido: `_scores(..., para_ranking=True)` manda los no puntuables a
`-inf`; `predict_rating` conserva `media_global`, que ahí sí es el fallback
correcto. Mismo criterio aplicado en `hybrid.py` (los marca inválidos para
la normalización, como ya hacía del lado de CF).

**Consecuencia para H3:** la afirmación previa de que Content-based era el
mejor modelo en cold-start (0.1167, por encima del Two-Tower) **era el
artefacto**. Con el número limpio (0.0659) queda claramente **por debajo**
del Two-Tower. H3 se sostiene en su forma débil (Content-based aporta señal
real de cold-start, 0.066 vs 0.002 de CF, y es el peor en agregado) pero
**no en la forma fuerte** ("es el mejor en cold-start").

**5) Resultados re-corridos sobre el protocolo común.**

**H1, multi-seed de 10 seeds** (`multiseed_v5_comun.csv`). Arreglar todo
**fortaleció al Two-Tower**, como correspondía, porque los tres sesgos
(caché desactualizado, filtro de entrenamiento, y antes la fuga) iban todos
en su contra:

| Métrica | CF | Two-Tower | Δ | Seeds | Wilcoxon POR USUARIO | (Δ en v4) |
|---|---|---|---|---|---|---|
| NDCG@10 | 0.5759 ± 0.0028 | **0.5967 ± 0.0055** | **+0.0207** | 10/10 | **3/10** con p<0.05 | (+0.0123, 0/10) |
| Recall@10 | 0.4497 ± 0.0036 | **0.4921 ± 0.0050** | **+0.0424** | 10/10 | **10/10** con p<0.05 | (+0.0298) |
| Hit cold | 0.0013 ± 0.0007 | **0.1788 ± 0.0026** | **137x** | 10/10 | -- | (108x) |
| Hit warm | **0.3011 ± 0.0018** | 0.2621 ± 0.0028 | −0.0390 | 0/10 | -- | (−0.0361) |

La ventaja en NDCG casi se duplica (+0.0123 → +0.0207) y la significancia
por usuario pasa de 0/10 a 3/10 seeds -- sigue sin ser consistente, así que
la lectura honesta no cambia de forma ("ventaja consistente entre seeds,
chica frente a la varianza entre usuarios"), pero se refuerza. Recall y
cold-start quedan más contundentes que nunca.

**Full-catalog (protocolo común, 48.868 ítems):** la inversión **se
mantiene**, es un hallazgo robusto y no un artefacto de los bugs:

| Modelo | NDCG@10 | Recall@10 |
|---|---|---|
| Popularidad | 0.0093 | 0.0068 |
| **CF** | **0.0260** | **0.0203** |
| Two-Tower | 0.0189 | 0.0105 |
| **Router** | **0.0289** | **0.0215** |

Wilcoxon por usuario: Two-Tower vs CF p=0.034 (**a favor de CF**); Router vs
CF p=0.0011; Router vs Two-Tower p=0.0008 (**a favor del Router en ambas**).
Confirmado: con negativos sampleados gana el Two-Tower, contra el catálogo
completo gana CF, y **el Router gana bajo los dos protocolos**.

**Beyond-accuracy (protocolo común):** sin cambios sustantivos respecto de
la medición anterior -- el Two-Tower sigue cubriendo ~4x más catálogo y
recomendando lo menos popular:

| Modelo | Cobertura | Gini | Novedad | Diversidad |
|---|---|---|---|---|
| Popularidad | 0.07% | 1.000 | 11.21 | 0.6176 |
| CF | 1.04% | 0.997 | 9.62 | 0.6270 |
| **Two-Tower** | **4.07%** | **0.984** | **11.77** | 0.6057 |
| Router | 1.41% | 0.996 | 10.06 | **0.6281** |

**Router (5 seeds pareados, protocolo común):** NDCG **0.6116 ± 0.0013**,
Recall **0.4957 ± 0.0033**, hit_cold 0.1414, hit_warm 0.2769. Gana a los dos
modelos en 5/5 seeds, en las dos métricas. Wilcoxon **por usuario**: contra
CF significativo en **5/5** seeds (p entre 4e-14 y 3e-22); contra el
Two-Tower en **4/5** para NDCG y 3/5 para Recall (el seed 4 no da
significativo porque ahí el Two-Tower solo rindió inusualmente bien,
0.6035). Sigue siendo el único resultado que supera a ambas baselines con
significancia a nivel usuario.

## 2026-09-09 — TABLA MAESTRA v5 (DEFINITIVA): protocolo común, caché arreglado, todos los bugs corregidos

Reemplaza la v4 y todas las anteriores. Protocolo: **todos los modelos
entrenan sobre `train_comun` y se evalúan sobre `test_comun`** (los 48.943
libros con resumen, el universo que todos pueden representar), evaluador
corregido (shuffle de candidatos + exclusión del historial), embeddings de
`resumen` regenerados (cobertura 100% del universo), críticas sin fuga
temporal, y el fix de `content_based` (no puntuables al fondo, no al medio).
Filas de ranking de CF/Two-Tower = 10 seeds; Router = 5 seeds; resto seed=42.

| Modelo | RMSE | NDCG@10 | Recall@10 | Hit cold | Hit warm | Cobertura |
|---|---|---|---|---|---|---|
| Popularidad | 2.2363 | 0.3958 | 0.2827 | 0.0000 | 0.2011 | 0.07% |
| Content-based (resumen) | 2.2388 | 0.1414 | 0.1061 | 0.0659 | 0.0667 | -- |
| Item-kNN (k=2000, shrink=1000) | 2.2870 | 0.5531 | 0.4311 | 0.0013 | 0.2900 | -- |
| CF clásico | **2.1974** | 0.5759 | 0.4497 | 0.0013 | **0.3011** | 1.04% |
| Neural CF (regresión) | 2.2414 | -- | -- | -- | -- | -- |
| Neural CF (ranking) | -- | 0.5226 | 0.4136 | 0.0024 | 0.2787 | -- |
| Two-Tower (regresión) | 2.2385 | -- | -- | -- | -- | -- |
| Two-Tower (ranking, final) | -- | 0.5967 | 0.4921 | **0.1788** | 0.2621 | **4.07%** |
| **ROUTER (umbral=10)** | -- | **0.6116** | **0.4957** | 0.1414 | 0.2769 | 1.41% |

**Estado final de las hipótesis (v5):**
- **H1 -- sostenida con negativos sampleados, invertida en full-catalog.**
  Two-Tower supera a CF en NDCG (+0.0207, 10/10 seeds, per-usuario 3/10) y
  en Recall (+0.0424, 10/10, per-usuario **10/10**); contra el catálogo
  completo gana CF (p=0.034). Están cerca y el protocolo decide.
- **H2 (cold-start) -- confirmada, es el resultado más grande: 137x**
  (0.1788 vs 0.0013), 10/10 seeds, con todo corregido.
- **H3 -- sostenida solo en su forma débil.** Content-based aporta señal
  real de cold-start (0.0659 vs 0.0013 de CF) y es el peor en agregado,
  pero **no es el mejor en cold-start**: el Two-Tower lo triplica. La
  versión anterior ("Content-based es el mejor en cold-start") era el
  artefacto de `media_global`.
- **H4 -- rechazada** (fuga temporal de reseñas; el modelo final no usa
  críticas).
- **APORTE PRINCIPAL -- el Router.** NDCG 0.6116 vs 0.5759 (CF) y 0.5967
  (Two-Tower); gana a ambos en 5/5 seeds y bajo **los dos protocolos** de
  evaluación, con significancia por usuario. Es la única conclusión de la
  tesis robusta a todo lo que probamos.

## 2026-09-09 — Item-kNN: la baseline que faltaba (y no gana)

**Por qué se agrega:** Dacrema, Cremonesi & Jannach (RecSys 2019), *"Are we
really making much progress?"*, mostró que baselines simples bien tuneadas
--item-kNN sobre todo-- le ganan a la mayoría de los modelos neuronales
publicados cuando reciben el mismo esfuerzo de tuning. Es **la** comparación
que un jurado del área pide frente a un Two-Tower, y su ausencia era el
flanco más fácil de atacar de esta tesis. Implementado en
[item_knn.py](src/models/item_knn.py) con la formulación estándar de ese
paper: `sim(i,j) = <x_i,x_j> / (||x_i||·||x_j|| + shrink)`, top-k vecinos
por ítem, score ponderado por rating. Mismo protocolo y mismo esfuerzo de
tuning que el resto (`train_tune_comun`/`validation_comun`, nunca test).

**Tuning (validación).** El primer barrido dio el óptimo *en el borde*
(k=500, shrink=500), así que se extendió hasta que aplanó:

| k | shrink | NDCG@10 | Recall@10 | RMSE |
|---|---|---|---|---|
| 50 | 0 | 0.3290 | 0.2218 | 1.9523 |
| 100 | 500 | 0.3735 | 0.2755 | 1.9526 |
| 500 | 500 | 0.3801 | 0.2896 | 1.9256 |
| 500 | 1000 | 0.3824 | 0.2935 | 1.9255 |
| 1000 | 2000 | 0.3828 | 0.2958 | 1.9203 |
| **2000** | **1000** | **0.3843** | **0.2970** | **1.9120** |
| 2000 | 2000 | 0.3819 | 0.2937 | 1.9151 |
| **CF clásico (referencia, misma partición)** | | **0.4032** | **0.3147** | **1.8116** |

Se eligió `k=2000, shrink=1000`. Nótese que la mejora se aplanó (+0.004 al
cuadruplicar k de 500 a 2000), o sea que el máximo está encontrado, no
cortado por falta de barrido.

**Resultado: el item-kNN NO le gana a CF en este dataset** (0.3843 vs
0.4032 de NDCG en validación; también peor en Recall y RMSE). La advertencia
de Dacrema et al. **no se materializa acá**: la factorización matricial
(ALS/SVD) es más fuerte que el kNN bien tuneado sobre estos datos. Es un
resultado honesto y útil para la defensa: confirma que **CF era la baseline
correcta contra la cual comparar el Two-Tower desde el principio**, y que la
comparación central de la tesis no estaba midiendo contra un rival débil.

Nota: `hitrate@10_cold` del kNN queda clavado en el piso de ruido, como
corresponde -- un kNN colaborativo no puede decir nada de un ítem sin
interacciones, igual que CF y Neural CF.

**Sobre test** (k=2000/shrink=1000, protocolo común, 5 seeds de evaluación
-- el modelo es determinístico, no tiene seed de entrenamiento):
NDCG@10 = **0.5531 ± 0.0016**, Recall@10 = 0.4311 ± 0.0015, RMSE 2.2870,
hit_cold 0.0013, hit_warm 0.2900. Confirma en test lo visto en validación:
queda **por debajo de CF** (0.5759) y bastante por debajo del Two-Tower
(0.5967) y del Router (0.6116). Entra a la tabla maestra v5 como sexta
baseline.

## 2026-09-10 — Cierre del código: reproducibilidad, seudonimización y tabla final regenerable

**Qué se hizo** (pedido de Matt: "terminemos al 100% el código antes de
escribir"). El problema de fondo era que **los números de la tabla maestra
salían de scripts `python -c` que no existían como archivos**: solo quedaban
los `.log`. Hoy la tabla se regenera con
`python experimentos/01_tabla_maestra.py`.

- **`src/config_final.py`**: fuente única de verdad de la config de cada
  modelo y de la carga de datos. Antes estaba duplicada en cuatro lugares
  (yaml, script de multi-seed, defaults del router, scripts sueltos).
  `experiment.py` delega ahí y ahora soporta los 9 modelos (no conocía
  `router` ni `item_knn`) y carga el protocolo común (cargaba `train.parquet`,
  o sea que **no reproducía la v5**).
- **`tests/test_invariantes.py`**: 10 tests, uno por cada bug que invirtió o
  distorsionó una conclusión. No es cobertura genérica: es blindaje de los
  invariantes que costaron caro.
- **Seudonimización ejecutada** (`src/data/anonimizar.py`): eliminados
  nombre, ciudad y fecha de nacimiento; `id_lector` reemplazado por `L<n>`
  con mapa aparte no publicable. De paso apareció que 1.218 lectores solo
  existían en `criticas` y quedaban sin mapear -- corregido, y el script es
  idempotente.
- Higiene: `.gitignore` (de 82 `.log` sueltos a 11 entradas), scraping a
  `scraping/`, y `README.md` con las decisiones metodológicas.

**Dos bugs nuevos encontrados en el proceso:**

1. **El Two-Tower no es determinista dentro de un proceso.** La
   inicialización de pesos SÍ lo es (verificado: idéntica), pero el
   entrenamiento no -- torch en CPU usa 8 hilos y las reducciones paralelas
   suman floats en orden variable. Dos fits con el mismo seed difieren en
   ~0.003 de NDCG, la mitad de la varianza entre seeds (±0.0055). No se
   fuerza `set_num_threads(1)` porque cuesta ~8x en tiempo y no compensa.
   **Corolario para la tesis: ningún número de un solo seed debe citarse
   como exactamente reproducible** -- por eso todo lo reportado son medias
   multi-seed con desvío.

2. **La evaluación dependía del orden de las filas.** Detectado porque al
   seudonimizar cambió hasta el número de Popularidad, que ni usa el
   `id_lector` para puntuar. Causa: un único flujo de RNG consumido en el
   orden del `groupby("id_lector")`, más el orden de los positivos dentro de
   cada grupo. Corregido: **RNG por usuario** derivado de `(seed, id_lector)`
   con hash estable (blake2b, no `hash()`, que cambia entre procesos) y
   **orden canónico** de candidatos antes de barajar. Verificado: idéntico
   hasta el octavo decimal con las filas barajadas o reordenadas por otro
   criterio.

**TABLA MAESTRA FINAL (regenerable, 5 seeds, evaluador corregido, datos
seudonimizados):**

| Modelo | RMSE | NDCG@10 | Recall@10 | Hit cold | Hit warm |
|---|---|---|---|---|---|
| Popularidad | 2.2363 | 0.3935 | 0.2829 | 0.0000 | 0.2020 |
| Content-based (resumen) | 2.2388 | 0.1391 | 0.1036 | 0.0666 | 0.0677 |
| Item-kNN | 2.2870 | 0.5533 | 0.4316 | 0.0017 | 0.2896 |
| CF clásico | **2.1974** | 0.5756 | 0.4496 | 0.0017 | **0.3005** |
| Neural CF (regresión) | 2.2407 | -- | -- | -- | -- |
| Neural CF (ranking) | -- | 0.5203 | 0.4147 | 0.0017 | 0.2760 |
| Two-Tower (regresión) | 2.2395 | -- | -- | -- | -- |
| Two-Tower (ranking) | -- | 0.5969 | 0.4917 | **0.1790** | 0.2621 |
| **ROUTER (umbral=10)** | -- | **0.6119** | **0.4970** | 0.1409 | 0.2764 |

**Ninguna conclusión se movió** respecto de la v5: CF 0.5759→0.5756,
Two-Tower 0.5967→0.5969, Router 0.6116→0.6119. Las diferencias están en el
tercer o cuarto decimal, dentro del ruido -- que es exactamente lo que se
espera después de tocar el evaluador y renombrar a todos los lectores. Estos
son los números a citar en la tesis, y salen de correr un script del repo.

**Nota sobre cómo cambiaron los números a lo largo de la sesión:** la
dirección fue siempre la misma -- cada bug corregido (fuga de críticas,
sesgo de orden de candidatos, caché desactualizado, filtro asimétrico de
entrenamiento, `media_global` en content_based) movía los resultados, y los
últimos tres iban **en contra** del Two-Tower. Por eso su ventaja creció al
limpiarlo todo, mientras que la de las críticas (H4) desapareció. Que las
conclusiones se hayan movido tanto es en sí un argumento del Cap. 6: en
sistemas de recomendación, el protocolo de evaluación no es un detalle
administrativo, decide el resultado.
