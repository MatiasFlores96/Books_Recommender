# Resultados — Tesis RecSys sobre quelibroleo.com

*Bitácora de hallazgos a medida que se van generando, en orden cronológico
(agosto a noviembre de 2026). Cada entrada tiene los números de su momento: los
resultados finales son los de la re-corrida v10 (entrada del 2026-11-09, casi
al final), y los CSV que reemplazó cada versión están en
`resultados/historico/`. Algunas entradas citan archivos que ya no están en el
repositorio, como el plan de trabajo de julio o los informes de los
experimentos 23 y 24, que pasaron a ser los Anexos A y B
(`informes/tablas_anexos.md`): la revisión del 2026-11-09, al final, dice
cuáles salieron y por qué.*

---

## 2026-08-31 — Scraping completo de críticas de texto (H4)

**Qué se hizo:** corrida completa de [scraping/05_criticas_libros.py](scraping/05_criticas_libros.py)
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
Datos: `notebooks/criticas_sentimiento_sample.csv`, que no se versiona desde el
2026-11-09 porque guarda el texto de las críticas (el script lo regenera).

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

**Qué se hizo:** `notebooks/multiseed_two_tower_vs_cf.py` (su sucesor es
[experimentos/02_h1_multiseed.py](experimentos/02_h1_multiseed.py)),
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
- 1 caso de overlap train/test (`L4704`/`frankenstein-1`) — verificado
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

**Caso 1 — Muy activo** (`L3531`, 2.262 interacciones en train, domina
Histórica y aventuras): Popularidad da bestsellers genéricos sin relación;
CF da 5 libros de Harry Potter seguidos, sin conexión con el historial real
del usuario; Content-based falla por completo ("Plantas medicinales",
"Aprende coreano fácil" — la señal se diluye entre 2.262 libros de todo
tipo); **Two-Tower acierta el género dominante** (Histórica y aventuras:
El Faraón Negro, Alatriste, Circo Máximo) — el mejor de los cuatro acá.

**Caso 2 — Cold-start de lector** (`L2165`, 0 interacciones en
train): ningún modelo tiene señal real. CF y Two-Tower devuelven
literalmente la misma lista — el fallback `candidatos[:k]` cuando el
lector no está en `lector_idx`. **Hallazgo importante:** la recomendación
"distinta" de content-based en este caso NO es señal real — es un
artefacto de cómo `np.argsort` desempata cuando todos los scores son
iguales (media_global constante, porque no hay interacciones para ponderar).
Confirma en un caso concreto algo que ya estaba en el diseño: H2/H3 cubren
cold-start de **ítem**, no de **lector** — ningún modelo de los que
implementamos resuelve un lector completamente nuevo.

**Caso 3 — Gustos nicho** (`L9788`, 15 interacciones, domina Poesía/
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

**[SUPERADO 2026-09-16: con el Two-Tower actual esta comparacion da p=0.495, o sea EMPATE, no inversion. Ver "Significancia del router".]** Wilcoxon por usuario: Two-Tower vs CF p=0.034 (**a favor de CF**); Router vs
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
modelos en 5/5 seeds, en las dos métricas. **[SUPERADO 2026-09-16: contra el Two-Tower actual el router es significativo por usuario en 1/5 seeds, y en Recall la diferencia es +0.0001. Contra CF sigue siendo 5/5.]** Wilcoxon **por usuario**: contra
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
  completo gana CF (p=0.034). Están cerca y el protocolo decide. **[SUPERADO 2026-09-16: bajo catalogo completo ya no gana CF, EMPATAN (p=0.495). El protocolo no da vuelta el ganador: hace desaparecer la ventaja.]**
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
  (Two-Tower); **[SUPERADO 2026-09-16: gana a CF en 5/5 pero al Two-Tower solo en 1/5 bajo protocolo sampleado; bajo catalogo completo si gana a los dos.]** gana a ambos en 5/5 seeds y bajo **los dos protocolos** de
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
  idempotente. *[CORREGIDO 2026-09-21: eran 1.218 críticas de 733 lectores,
  y el parche les dio un seudónimo por fila. Ver "Revisión de integridad de
  datos y reproducibilidad", 2026-09-21.]*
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

## 2026-09-13/14 — Re-tuning de TODOS los modelos bajo el protocolo común

**Por qué:** Matt preguntó si validación y test se habían usado con la misma
lógica para todos los modelos. La respuesta honesta era **mitad y mitad**: la
evaluación final SÍ era uniforme (los 9 modelos pasan por
`cargar_datos(comun=True)` y el mismo evaluador, verificable en código), pero
la **selección de hiperparámetros no**: la mayoría se tuneó sobre
`train_tune`/`validation` sin filtrar y solo item-kNN sobre los `_comun`.
Además los barridos eran comandos sueltos sin registro del split, o sea que
no se podían auditar desde el repo.

Se agregó [experimentos/03_tuning.py](experimentos/03_tuning.py), que
re-tunea todo sobre `train_tune_comun`/`validation_comun` y guarda cada
barrido en `resultados/tuning_*.csv`. **Método: verificación coordenada a
coordenada** -- se varía un hiperparámetro por vez alrededor de la config
elegida y se compara. No es búsqueda exhaustiva (serían 10-15 h) sino la
pregunta que corresponde: *con todos los modelos sobre los mismos datos,
cada elección sigue siendo la mejor de su entorno?*

**Resultado: de 9 modelos, 7 confirmaron su configuración.** Los dos que
cambiaron:

**1. Popularidad estaba subtuneada, y bastante.** Su `m=20` era un default
puesto el primer día que nunca recibió un barrido, mientras todos los demás
modelos sí lo recibieron:

| m | NDCG@10 (validación) |
|---|---|
| 5 | 0.2752 |
| **20 (el original)** | **0.3806** |
| 100 | 0.4263 |
| 500 | 0.4371 |
| **2000 (adoptado)** | **0.4392** |
| 5000 | 0.4393 |
| 10000 | 0.4392 |

**+0.059 de NDCG, +15% relativo.** Se adopta `m=2000`: la curva llega a un
plateau entre 2000 y 10000 (las diferencias ahí son de 0.0001, ruido) y ante
un plateau se toma el menor por parsimonia. Interpretación: con `m` alto el
promedio bayesiano deja de premiar "mejor promedio con poco respaldo" y pasa
a premiar "muy valorado **y** con mucho volumen", que es un recomendador
bastante mejor.

**Esto importa para la defensa:** es exactamente la crítica de Dacrema et al.
(2019) -- que los modelos neuronales ganan contra baselines subtuneadas --
aplicada a esta propia tesis. Corregirlo **va en contra del resultado que
queríamos**, y por eso había que hacerlo. Popularidad sube de ~0.39 a ~0.45
en test; no cambia el orden de los modelos, pero el número honesto es ese.

**2. CF: `svd_factors` 50 → 20** (RMSE 1.8116 → 1.8089). Marginal.
De paso se corrigió un error de método propio: se estaban tuneando los
parámetros del SVD contra NDCG, cuando el ranking de CF lo hace ALS y el SVD
solo interviene en `predict_rating`. Se detectó porque `svd_reg_all` daba
NDCG **idéntico** en los tres valores. Ahora cada backend se tunea contra su
métrica (`cf_classic` por NDCG, `cf_classic_rmse` por RMSE).

**3. Two-Tower: `epochs` 5 → 10.** El barrido dio +0.0055, y como el modelo
tiene ~0.003 de ruido entre corridas se verificó con 3 seeds: gana **3/3**
(0.4084 → 0.4139). Se adopta. `cs_drop=0.5` (+0.0017) y `n_negativos=16`
(+0.0016) también "mejoraban" pero **por debajo del ruido**: no se adoptan.

**El barrido del Two-Tower confirma todas las decisiones de diseño**, que es
el resultado más útil de esta ronda para el Cap. 6 -- cada parámetro se
degrada al moverlo:

| Variante | Δ NDCG |
|---|---|
| `use_autor=False` | **−0.0169** (el autor es lo que más aporta) |
| `content_source=ambos` | **−0.0135** (confirma que `resumen` gana sin la fuga) |
| `emb_dim=64` | −0.0081 |
| `n_negativos=4` | −0.0053 |
| `use_genero=False` | −0.0035 |
| `cs_drop=0.0` | −0.0033 (el cold-start dropout aporta) |

**Se sostienen sin cambios:** CF (ranking), Content-based (`resumen` le gana
a `ambos` por 0.0069 y a `criticas_con_fallback` por 0.0226), item-kNN (las
mejoras encontradas son de +0.001, ruido), Neural CF en sus dos objetivos,
Two-Tower regresión y el router (`umbral=10` sigue siendo el mejor, con la
curva plana entre 0 y 20).

---

## TABLA MAESTRA v6 — ESTADO DEFINITIVO (2026-09-14)

Regenerada de punta a punta con las tres configs re-tuneadas
(`popularity.m=2000`, `cf_classic_rmse.svd_factors=20`, `two_tower.epochs=10`),
vía `experimentos/01_tabla_maestra.py` (5 seeds) y `experimentos/02_h1_multiseed.py`
(10 seeds). Todos los modelos sobre el PROTOCOLO COMÚN y construidos desde
`src/config_final.py`, así que no queda ningún número en el repo que venga de
una config escrita a mano.

| Modelo | RMSE | NDCG@10 | Recall@10 | hit cold | hit warm |
|---|---|---|---|---|---|
| Popularidad | 2.2363 | 0.4581 | 0.3298 | 0.0000 | 0.2310 |
| Content-based (resumen) | 2.2388 | 0.1391 | 0.1036 | 0.0666 | 0.0677 |
| Item-kNN | 2.2870 | 0.5533 | 0.4316 | 0.0017 | 0.2896 |
| CF clásico | **2.1950** | 0.5756 | 0.4496 | 0.0017 | **0.3005** |
| Neural CF (regresión) | 2.2407 | 0.4100 | 0.3001 | 0.0017 | 0.2103 |
| Neural CF (ranking) | (6.5364)† | 0.5203 | 0.4147 | 0.0017 | 0.2760 |
| Two-Tower (regresión) | 2.2395 | 0.2736 | 0.1959 | 0.0499 | 0.1319 |
| Two-Tower (ranking) | (5.1631)† | 0.6055 | **0.4997** | **0.1939** | 0.2590 |
| **ROUTER** | 2.1950 | **0.6125** | 0.4994 | 0.1424 | 0.2762 |

**† El RMSE de los modelos entrenados para rankear NO es comparable con el
resto de la columna, y por eso va entre paréntesis en vez de en blanco.** La
loss pairwise (BPR) es invariante a transformaciones monótonas del score: solo
penaliza que el positivo quede por encima del negativo, nunca dónde caen en la
recta real. La escala de salida queda por lo tanto **indeterminada**, y el 5.16
del Two-Tower no dice "predice el rating 2.5 veces peor que CF" sino "la salida
no vive en la escala 1-10". Se reporta el número igual —ocultarlo deja una celda
vacía que el lector no puede auditar— pero leerlo como calidad de predicción
sería un error de interpretación. Ver el caveat en el propio código
(`two_tower.py`, `predict_rating`). El RMSE del router es el de CF, que es quien
atiende `predict_rating` en la arquitectura conmutada.

**Las filas de regresión sí llevan sus métricas de ranking, y son legítimas:**
`rank_topk` ordena los candidatos por rating predicho, que es una estrategia de
recomendación real y desplegable (de hecho es la estrategia ingenua clásica).
**Ojo con cómo se interpreta esta comparación** (corregido 2026-09-14): NO es un
experimento controlado. La variante de regresión del Two-Tower corre **sin
`use_autor` ni `use_editorial`** (nunca se le agregaron: los categóricos se
incorporaron para cold-start en ranking) y con `l2=0.001` en vez de 0.0. O sea
que entre las dos filas cambia el objetivo **y** la arquitectura. Los
categóricos valen ~+0.019 en validación, o sea ~6% de la diferencia observada,
así que la conclusión de fondo aguanta con holgura — pero la diferencia no es
atribuible al objetivo en su totalidad, y hay que enunciarlo así o correr la
variante de regresión con los mismos categóricos para tener la atribución
limpia (pendiente).

| Arquitectura | NDCG@10 regresión | NDCG@10 ranking | Δ |
|---|---|---|---|
| Neural CF | 0.4100 | 0.5203 | **+0.1103** |
| Two-Tower | 0.2736 | 0.6055 | **+0.3319** |

Es decir: **entrenar la misma red con una loss de ranking en vez de MSE vale más
que cualquier decisión de arquitectura tomada en toda la tesis** (para
dimensionar: el aporte del `autor`, la feature más valiosa del Two-Tower, es
+0.017). Y el efecto es mucho mayor en el Two-Tower que en Neural CF, lo cual
tiene sentido: el Two-Tower tiene más capacidad de representación, y bajo MSE la
gasta en calibrar la magnitud del rating en vez de en ordenar. Corolario
práctico para el Cap. 6: **un modelo de contenido rico entrenado con MSE
desperdicia justamente aquello que lo hacía prometedor** — el Two-Tower de
regresión (0.2736) queda por debajo hasta de Popularidad (0.4581).

**Qué se movió respecto de la v5.** Solo las filas re-tuneadas; **el orden de
los modelos no cambia en ninguna métrica**:

| | v5 | v6 | Δ |
|---|---|---|---|
| Popularidad NDCG | 0.3935 | **0.4581** | +0.0646 |
| CF RMSE | 2.2022 | **2.1950** | −0.0072 |
| Two-Tower NDCG | 0.5967 | **0.6055** | +0.0088 |
| ROUTER NDCG | 0.6116 | **0.6125** | +0.0009 |

### H1 se FORTALECE: la significancia por usuario pasa de 3/10 a 8/10 seeds

Multi-seed de 10 seeds, CF vs Two-Tower, Wilcoxon **pareado por usuario**:

| | v5 (epochs=5) | v6 (epochs=10) |
|---|---|---|
| NDCG@10 CF | 0.5759 ± 0.0024 | 0.5759 ± 0.0024 |
| NDCG@10 Two-Tower | 0.5967 ± 0.0043 | **0.6058 ± 0.0050** |
| Δ NDCG | +0.0207 | **+0.0299** |
| seeds con TT > CF | 10/10 | 10/10 |
| **Wilcoxon por usuario p<0.05** | **3/10** | **8/10** |
| Recall@10 CF / TT | 0.4489 / 0.4921 | 0.4489 / **0.4987** |
| Recall: Wilcoxon por usuario | 10/10 | 10/10 |
| hit cold CF / TT | 0.0016 / 0.1790 | 0.0016 / **0.1930** (119x) |
| hit warm CF / TT | 0.3000 / 0.2600 | 0.3000 / 0.2588 |

Los dos seeds que no alcanzan significancia son el 42 (p=0.199) y el 5
(p=0.070) — ambos con el TT igual por delante en la media, simplemente con
menos margen. Entre medias de seed el resultado es contundente
(wilcoxon p=0.002 — el mínimo posible con n=10 —, t-test p=4.5e-8), pero ese
test solo mide consistencia frente a la aleatoriedad del entrenamiento; **el
que habla de la diferencia por usuario es el pareado, y ahora sí se sostiene
en la mayoría de los seeds**.

**Cómo redactar H1 ahora.** Hasta la v5 había que escribir "ventaja pequeña y
consistente pero no significativa por usuario". Con la v6 se puede afirmar
directamente: *bajo el protocolo de 100 negativos sampleados, el Two-Tower
supera a CF en NDCG@10 (+0.0299) y Recall@10 (+0.0497), en 10/10 seeds, con
significancia por usuario en 8/10 y 10/10 seeds respectivamente*. **Sigue
valiendo la salvedad del protocolo**: con full-catalog la comparación se
invierte a favor de CF, y lo único robusto a los dos protocolos es que el
router gana. Eso no lo cambia esta corrida.

### Lección metodológica: no era falta de muestra, era un modelo subentrenado

Veníamos discutiendo si la baja significancia por usuario de la v5 se debía a
falta de potencia estadística (pocos usuarios en test) y si convenía ampliar
el conjunto de test para detectarla. La respuesta es que no: **con el mismo
conjunto de test, exactamente los mismos usuarios y el mismo evaluador, subir
`epochs` de 5 a 10 movió la significancia de 3/10 a 8/10 seeds.** El efecto
era chico porque el modelo estaba subentrenado, no porque la muestra fuera
insuficiente. Ampliar test habría sido tratar un problema de entrenamiento
como si fuera uno de medición — y además habría contaminado el holdout.

Es el reverso exacto del hallazgo sobre Popularidad de esta misma ronda: ahí
una **baseline** subtuneada inflaba la ventaja del modelo propuesto; acá el
**modelo propuesto** subtuneado la deprimía. Las dos correcciones se hicieron
en el mismo barrido y ninguna se eligió por conveniencia: una resta y la otra
suma. Vale mencionarlo en el Cap. 6 como argumento de que el protocolo de
tuning fue simétrico.


---

## El RMSE de los modelos de ranking es escala, no calidad (2026-09-14)

`experimentos/04_calibracion.py`. La tabla maestra reporta RMSE 5.18 para el
Two-Tower de ranking y 6.50 para Neural CF, contra 2.1950 de CF clásico. Leído
ingenuamente eso diría "el Two-Tower predice el rating 2,4 veces peor". Este
experimento muestra que es una lectura equivocada, **midiéndolo** en vez de
argumentándolo desde la teoría de la loss.

**Método.** Se ajusta un mapa monótono score → rating **usando solo train** y se
recalcula todo el pipeline de evaluación. Como la transformación es monótona no
puede cambiar el orden de ningún ranking; se verifica igual empíricamente,
corriendo el evaluador completo, en vez de darlo por sentado.

| Modelo | Calibración | RMSE | MAE | NDCG@10 | Recall@10 | Ranking |
|---|---|---|---|---|---|---|
| Two-Tower | ninguna | 5.1825 | 4.4221 | 0.5987 | 0.4917 | — |
| Two-Tower | **afín** | **2.3109** | 1.6733 | 0.5987 | 0.4917 | **idéntico** |
| Two-Tower | isotónica | 2.3282 | 1.6974 | 0.5987 | 0.4917 | **idéntico** |
| Neural CF | ninguna | 6.5031 | 5.5448 | 0.5194 | 0.4147 | — |
| Neural CF | **afín** | **2.3084** | 1.6510 | 0.5194 | 0.4147 | **idéntico** |
| Neural CF | isotónica | 2.3090 | 1.6445 | 0.5194 | 0.4147 | **idéntico** |

El mapa ajustado es `rating ≈ 0.1379 · score + 6.5990` para el Two-Tower
(pendiente positiva, o sea preservación exacta del orden) y
`rating ≈ 0.1220 · score + 7.1277` para Neural CF. Los scores crudos viven en
[−1.87, 13.33] y [−6.02, 6.47] respectivamente: ninguno de los dos está cerca
de la escala 1-10, que es justamente el punto.

**Conclusión 1 — el 96% de la brecha era escala.** La distancia del Two-Tower a
CF pasa de 2.9875 a **0.1159**: el 96,1% del "problema de RMSE" era la unidad de
medida (97,4% en Neural CF). El número original no medía capacidad de predecir
el rating, medía que nadie le había pedido al modelo que la salida viviera en
[1,10] — y BPR nunca se lo pide, porque solo penaliza el orden relativo del
positivo contra el negativo.

**Conclusión 2 — pero el 4% restante es real, y hay que decirlo.** Calibrado, el
Two-Tower queda en 2.3109, todavía **peor que CF (2.1950) y peor que
Popularidad (2.2363)**. O sea: la crítica "el Two-Tower de ranking no es un buen
predictor de rating" sobrevive a la corrección, solo que con la magnitud
correcta (0.12 de RMSE, no 3.0). Ordenar bien no implica estimar bien la
magnitud, y este experimento separa las dos cosas en vez de confundirlas.

**Conclusión 3 — la relación score↔rating es esencialmente lineal.** La
calibración isotónica, que es estrictamente más flexible y por lo tanto ajusta
train mejor, da **peor** RMSE en test que la afín (2.3282 vs 2.3109 en el
Two-Tower). Su libertad extra se gasta en varianza, no en señal: no hay
estructura no lineal que recuperar entre el score y el rating.

**Cómo reportarlo en el Cap. 6.** La celda de RMSE de los modelos de ranking va
con el número entre paréntesis y la nota al pie, nunca en blanco: ocultarlo deja
algo que el jurado no puede auditar. Este experimento es el respaldo de esa nota
y, de paso, un argumento metodológico propio — *comparar modelos entrenados con
objetivos distintos en una métrica que uno de ellos nunca optimizó exige
verificar primero que la métrica esté en la misma unidad para los dos.*

**Chequeo de reproducibilidad de regalo:** esta corrida da NDCG 0.598671 para el
Two-Tower con seed 42, idéntico hasta el 6º decimal al que registró el multi-seed
para ese mismo seed (0.5986710...). No contradice el no-determinismo documentado
(~0.003 entre fits), pero es una confirmación de que el pipeline es estable
cuando lo es.

---

## Artefacto desactualizado: el índice del caché de críticas quedó pre-seudonimización (2026-09-14)

Encontrado al construir las representaciones nuevas de críticas.
`embeddings_criticas_por_critica_index.parquet` se generó el 2026-09-09 01:21;
la seudonimización corrió el 2026-09-10. El índice guarda los `id_lector`
**viejos** (los nombres de usuario reales) mientras el resto del pipeline
ya usa `L<n>`. Intersección con `train.parquet`: **0 lectores**.

**Qué NO afecta.** Ningún número reportado. Los agregados
`embeddings_criticas.npy` / `_tune.npy` se construyeron el 2026-09-09, cuando
ambos lados estaban en el espacio de ids viejo, así que el filtro anti-fuga por
par (lector, libro) se aplicó correctamente; y quedan indexados por `id_libro`,
que la seudonimización no modificó. Siguen siendo válidos.

**Qué SÍ era.** Una mina: `build_criticas_embeddings_cache()` corrido hoy
habría filtrado 0 críticas y escrito embeddings vacíos **sin error**, y el
Two-Tower con `content_source=ambos` habría entrenado con media matriz de ceros
sin que nada avisara. Es el mismo patrón que el caché de `resumen` desactualizado
del 2026-09-09: artefactos derivados que envejecen respecto de sus fuentes.

**Fix.** `_indice_por_critica()` re-deriva `id_lector`/`id_libro` desde
`criticas.parquet` por `id_critica` (estable, matchea 100%), así que no hace
falta reencodear nada. Y `_verificar_pares()` ahora **falla ruidosamente** si el
filtro por par retiene menos del 50% de las críticas, en los tres constructores.
Lección general, ya repetida dos veces en este proyecto: un artefacto derivado
debe validar que sus claves siguen alineadas con las de sus fuentes, porque el
modo de falla natural es silencioso y a la baja.


---

## Features nuevas: `editorial` entra, las críticas quedan rechazadas por tercera vez (2026-09-14)

`experimentos/05_features_nuevas.py`, 3 seeds, train_tune_comun → validation_comun,
`criticas_variant="tune"`. Salen de dos preguntas: por qué el Two-Tower usa
`autor` como único categórico, y por qué no usa las reseñas.

| Config | NDCG@10 | Δ vs base | seeds | Recall@10 | hit cold | hit warm |
|---|---|---|---|---|---|---|
| base (autor, resumen) | 0.4149 | — | — | 0.3402 | 0.1650 | 0.2058 |
| **autor + editorial** | **0.4188** | **+0.0040** | **3/3** | **0.3474** | **0.1695** | 0.2057 |
| solo editorial | 0.4101 | −0.0048 | 0/3 | 0.3381 | 0.1292 | 0.2136 |
| sin categóricos | 0.3998 | −0.0150 | 0/3 | 0.3306 | 0.1060 | 0.2166 |
| resumen + crít. polaridad | 0.4052 | −0.0096 | 0/3 | 0.3314 | 0.0708 | 0.2287 |
| críticas por polaridad | 0.3932 | −0.0217 | 0/3 | 0.3122 | **0.0114** | **0.2404** |
| perfil lector = críticas | 0.3855 | −0.0294 | 0/3 | 0.3164 | 0.1402 | 0.1986 |

### `editorial` aporta, pero poco, y se sabe por qué

Gana 3/3 seeds en NDCG (+0.0049/+0.0051/+0.0019) y 3/3 en Recall
(+0.0042/+0.0060/+0.0114). Es el mismo estándar con el que se adoptó
`epochs=10` (+0.0055, 3/3).

El mecanismo se lee en la columna de cold-start: sin categóricos 0.1060 →
solo editorial 0.1292 → solo autor 0.1650 → ambos 0.1695. **`editorial` sola
aporta señal real** (+0.023 de hit_cold sobre no tener categóricos) pero menos
que `autor`, y **sumada encima de `autor` aporta poco**.

Eso confirma la predicción que se había hecho ANTES de correrlo a partir de
`NMI(autor, editorial) = 0.652`: un autor publica casi siempre con la misma
editorial, así que donde ambos se conocen la segunda es información repetida.
Su valor está concentrado en el segmento donde `autor` no llega — cubre el
96,4% de las filas frías contra el 65,7% del autor —, y ese segmento es chico
en agregado. La magnitud del efecto es coherente con el diagnóstico previo, no
una sorpresa.

### Las críticas: rechazadas en las tres formas, y ahora con el mecanismo medido

Se probaron dos representaciones nunca ensayadas, además del promedio simple
ya descartado:

**(a) Dos centroides por polaridad** (positivas/negativas separadas, corte en
la media de ratings 7.41, 53.393 vs 42.521 críticas). **−0.0217, 0/3.**

**(b) Perfil de lector a partir de lo que el lector escribió** (86,6% de los
usuarios de validación tienen críticas propias usables, mediana 8).
**−0.0294, 0/3 — el peor de toda la tanda.**

Pero el dato importante no es el signo, es **el trade-off que queda medido**:
la variante por polaridad da el **mejor hit_warm de toda la tanda (0.2404 vs
0.2058 de la base, +17%)** y al mismo tiempo **derrumba el cold-start a 0.0114
(vs 0.1650, 14x peor)**.

Esto convierte el rechazo de H4 en algo más preciso que "las reseñas no
sirven". El texto de reseñas **sí contiene señal de preferencia, y bastante**:
cuando el ítem tiene historia, mejora el ranking por encima del resumen
editorial. El problema es de disponibilidad, no de calidad: un libro sin
interacciones en entrenamiento no puede tener reseñas de pares en
entrenamiento, así que la señal vale cero exactamente en el segmento que el
Two-Tower tiene que cubrir. **Medido: de los 2.516 libros fríos del test, CERO
tienen una crítica usable.** Y el separar por polaridad, que sí recupera señal
(de ahí el salto en warm), no puede crear disponibilidad donde no hay.

### Lado usuario: segunda confirmación independiente

El perfil de lector construido con su propio texto es el peor resultado de la
tanda. Con esto hay **dos tests independientes** de features del lado lector —
contenido agregado de los ítems que puntuó, y texto que él mismo escribió —
ambos negativos. La decisión de diseño original (torre de usuario sin
features, solo ID) queda confirmada dos veces por vías distintas.

**Costo computacional, para el registro:** `ambos_polaridad` (content_dim=2323)
tarda ~2.000 s por fit contra ~400 s de la config base. Cinco veces más caro
para un resultado peor.

---

## El Two-Tower interno del router estaba desincronizado (2026-09-14)

`router.py` construía sus submodelos con los parámetros escritos a mano,
incluido **`epochs=5`**. Cuando la config final del Two-Tower pasó a
`epochs=10` en el re-tuning, la fila del router de la tabla maestra quedó
corriendo con un Two-Tower adentro peor entrenado que el de su propia fila de
la misma tabla — o sea, las dos filas no eran comparables entre sí.

Es el mismo patrón que ya había aparecido en `02_h1_multiseed.py`: parámetros
duplicados a mano en vez de leerse de `config_final`, que es exactamente el
modo de desincronización que ese módulo existe para evitar. Corregido:
`fit()` ahora llama a `crear_modelo("cf_classic")` y `crear_modelo("two_tower")`
(import diferido para no crear un ciclo) y acepta `**tt_overrides` para
ablations sobre el Two-Tower interno.

**Consecuencia:** la fila ROUTER de la tabla maestra (NDCG 0.6125) está medida
con un Two-Tower subentrenado adentro y hay que regenerarla. Se espera que
mejore.


---

## El Two-Tower NO estaba subtuneado: los 8 parámetros nunca barridos se sostienen (2026-09-14)

`experimentos/06_hiperparametros_nunca_tuneados.py`, 1 seed por punto sobre
validación, con el ruido de referencia de ~0.003 entre fits.

Al re-tunear bajo protocolo común apareció que Popularidad corría con `m=20`,
un default nunca barrido — una baseline subtuneada, que es la crítica de
Dacrema et al. (2019). Auditar el modelo propuesto con el mismo criterio
mostró que ocho parámetros suyos estaban en la misma situación: `l2`,
`learning_rate`, `batch_size`, `lr_schedule`, `num_hard_negatives`, `cat_drop`,
`cat_dim` y `use_id` nunca habían entrado a ninguna grilla.

| Variante | Δ NDCG | veredicto |
|---|---|---|
| `cat_dim=64` | +0.0024 | dentro del ruido |
| `num_hard_negatives=4` | +0.0023 | dentro del ruido |
| `learning_rate=0.003` | +0.0003 | dentro del ruido |
| `l2=1e-4` | +0.0003 | dentro del ruido |
| `l2=1e-5` | −0.0002 | dentro del ruido |
| `batch_size=4096` | −0.0006 | dentro del ruido |
| `cat_drop=0.1` | −0.0010 | dentro del ruido |
| `learning_rate=3e-4` | −0.0012 | dentro del ruido |
| `batch_size=2048` | −0.0014 | dentro del ruido |
| `learning_rate=0.01` | −0.0015 | dentro del ruido |
| `cat_drop=0.3` | −0.0019 | dentro del ruido |
| `cat_dim=16` | −0.0023 | dentro del ruido |
| `l2=1e-3` | −0.0024 | dentro del ruido |
| `cat_drop=0.5` | −0.0038 | peor |
| `batch_size=16384` | −0.0051 | peor |
| `lr_schedule=True` | −0.0087 | peor |

**Ninguna variante supera el ruido. No se adopta ninguna.**

**Por qué este resultado negativo es el más útil de la ronda.** Cierra la
simetría del protocolo de tuning con evidencia de los dos lados: la misma
auditoría encontró una baseline subtuneada (Popularidad, +0.065 de NDCG, **en
contra** del resultado propio) y un modelo propuesto que **no** lo estaba. La
afirmación "las baselines y el modelo propuesto recibieron el mismo trato" deja
de ser una declaración de buena fe y pasa a ser un resultado medido.

**`cat_drop` rechazado, con mecanismo.** Era la hipótesis mejor motivada de la
tanda: como `autor` mejora +68% los ítems fríos de autor conocido pero empeora
−0.047 los de autor no visto, apagar el categórico durante el entrenamiento
debería forzar una vía de respaldo por contenido. No ocurre — y el cold-start
**cae monótonamente** con la intensidad del dropout: 0.1650 (sin) → 0.1590
(0.1) → 0.1501 (0.3) → 0.1416 (0.5). **[SUPERADO 2026-09-21: esta secuencia mezcla la base del experimento 05 con la primera corrida del 06, hecha sin `editorial`. Con la config final y una sola corrida (seed 42) es 0.1689 → 0.1616 → 0.1518 → 0.1420: sigue monótona decreciente, la conclusión no cambia.]** El dropout no construye respaldo, quita
señal. El costo del `autor` en el segmento de autor desconocido queda como una
propiedad a reportar, no como algo que este mecanismo pueda corregir.

`lr_schedule` (warmup + cosine) se había descartado el 2026-09-08 en
condiciones ya superadas; re-medido con la config actual vuelve a dar negativo,
ahora con el margen más grande de la tabla (−0.0087).

---

## Los resultados negativos viejos se re-confirman con la config actual (2026-09-14)

`experimentos/07_revalidacion_negativos.py`, 3 seeds sobre validación. Los
descartes anteriores se habían medido con fuga de críticas, sin `autor`, sin
protocolo común o con `epochs=5`, así que no eran veredictos sobre la
configuración actual.

| Config | NDCG@10 | Recall@10 | hit cold | hit warm |
|---|---|---|---|---|
| híbrida (config final) | **0.4190** | **0.3483** | **0.1689** | 0.2063 |
| solo-ID (sin contenido) | 0.3652 | 0.2881 | 0.0114 | **0.2242** |
| solo-contenido (sin ID) | 0.3104 | 0.2463 | 0.1160 | 0.1672 |
| torre de usuario = items | 0.3922 | 0.3268 | 0.1479 | 0.2010 |

**La descomposición de la torre de item, leída por columna, es el trade-off
central de la tesis medido DENTRO de un solo modelo:**

- **Solo-ID tiene el mejor `hit_warm` de los cuatro (0.2242), por encima de la
  híbrida**, y `hit_cold` prácticamente nulo (0.0114) — el mismo piso que
  CF/Neural CF. Sin contenido, el Two-Tower *es* un modelo colaborativo, con
  sus virtudes y su límite.
- **Solo-contenido invierte el perfil**: recupera cold-start (0.1160) y pierde
  warm (0.1672, el peor).
- **La híbrida cede warm (0.2242 → 0.2063) para ganar cold (0.0114 → 0.1689)**
  y termina con el mejor NDCG agregado.

Y un detalle que no es un promedio: **el `hit_cold` de la híbrida (0.1689)
supera al de solo-contenido (0.1160)**, que es la variante que supuestamente
aporta esa capacidad. La combinación le gana a la parte — el embedding de ID,
aun apagado por `cs_drop` en entrenamiento, deja al modelo explotar mejor el
contenido en ítems fríos. Es evidencia de complementariedad real, no de
superposición de dos señales.

**Los tres descartes aguantan.** Pero uno cambia de magnitud y conviene
actualizar cómo se enuncia: **el aporte del ID es mucho mayor de lo que
indicaba la medición vieja.** Con fuga, híbrida vs solo-contenido daba
0.4020 vs 0.3994 (empate), lo que había llevado a escribir "el contenido carga
casi todo". Sin fuga y con la config actual es **0.4190 vs 0.3104**. La
conclusión correcta es que ID y contenido son complementarios de verdad, y la
versión anterior era un artefacto.

La torre de usuario con contenido de ítems sigue negativa (−0.0268). Sumado al
perfil de lector construido con su propio texto de críticas (−0.0294, ver
entrada anterior), hay **dos tests independientes por vías distintas** contra
las features del lado lector. La decisión de diseño original —torre de usuario
solo con ID— queda confirmada dos veces.

**Híbrido lineal CF + content-based, ahora con `content_based` corregido:**

| alpha | 0.0 | 0.3 | 0.5 | 0.7 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|
| NDCG@10 | 0.1216 | 0.2448 | 0.3455 | 0.3848 | 0.4008 | **0.4019** |
| hit cold | 0.0694 | 0.0103 | 0.0103 | 0.0103 | 0.0103 | 0.0103 |

Sigue siendo monótono hacia CF puro: no hay punto intermedio que gane, y el
cold-start se desploma apenas `alpha>0`. Es el contraste que le da valor al
router — **combinar por promedio de scores no funciona; conmutar por segmento
sí**. Los dos experimentos usan los mismos dos tipos de señal y difieren solo
en la regla de combinación.


---

## Cuánto de la brecha regresión-vs-ranking es el objetivo: 87,8% (2026-09-14)

`experimentos/08_objetivo_controlado.py`, 3 seeds sobre validación.

La tabla maestra invita a leer la diferencia entre las filas de regresión y de
ranking como "misma arquitectura, solo cambia el objetivo". No lo era: la
variante de regresión nunca había recibido los categóricos (`autor`,
`editorial` se incorporaron pensando en cold-start de ranking) y corre con
`l2=0.001`. Entre las dos filas cambiaba el objetivo **y** la arquitectura.
Este experimento separa las dos contribuciones.

| Config | NDCG@10 | RMSE | Recall@10 | hit cold |
|---|---|---|---|---|
| regresión (config actual, sin categóricos) | 0.2015 | 1.8339 | 0.1505 | 0.0461 |
| regresión + categóricos (l2=0.001) | 0.2265 | 1.8323 | 0.1631 | 0.1096 |
| regresión + categóricos (l2=0.0, **control**) | 0.2281 | 1.8312 | 0.1624 | 0.1095 |
| ranking + categóricos (config final) | **0.4204** | 4.8282 | 0.3483 | 0.1689 |

```
Brecha TOTAL (arquitecturas distintas):           +0.2189
Brecha CONTROLADA (misma arq., solo el objetivo): +0.1923
Atribuible a la arquitectura:                     +0.0266
=> el objetivo explica el 87,8% de la brecha
```

**Cómo enunciarlo en el Cap. 6.** Con el desglose medido, la afirmación fuerte
queda disponible sin salvedades: *entrenar la misma red con una pérdida de
ranking en lugar de MSE explica el 87,8% de la diferencia de NDCG entre las dos
variantes; el 12,2% restante corresponde a los atributos categóricos del ítem.*
Las dos versiones de la comparación van al capítulo porque responden preguntas
distintas: la controlada permite atribuir el efecto al objetivo, y la de "cada
uno en su mejor configuración" es la que corresponde para decidir qué desplegar.

**Cambio de configuración que sale de acá.** Los categóricos le hacen a la
variante de regresión un bien desproporcionado respecto de su costo: NDCG
0.2015 → 0.2265 (3/3 seeds), **hit_cold 0.0461 → 0.1096 (2,4x)** y RMSE
prácticamente idéntico (1.8339 → 1.8312), que es la métrica que esa variante
optimiza. Mejora mucho el ranking sin pagar nada en su objetivo propio: se
adoptan. `l2` se deja en 0.001 — con categóricos, `l2=0.0` da +0.0016 de NDCG
y −0.0011 de RMSE, ruido y además mezclado por seed (seed 42 favorece 0.001,
seeds 1 y 2 favorecen 0.0).

Consecuencia: la fila "Two-Tower (regresión)" de la tabla maestra hay que
regenerarla, igual que la del router.


---

# TABLA MAESTRA v7 — ESTADO DEFINITIVO (2026-09-14)

Regenerada de punta a punta después de adoptar `editorial` en el Two-Tower de
ranking, los categóricos en el de regresión, y de corregir el drift del router
(su Two-Tower interno corría con `epochs=5`). Todo desde `src/config_final.py`.

| Modelo | RMSE | NDCG@10 | Recall@10 | hit cold | hit warm |
|---|---|---|---|---|---|
| Popularidad | 2.2363 | 0.4581 | 0.3298 | 0.0000 | 0.2310 |
| Content-based (resumen) | 2.2388 | 0.1391 | 0.1036 | 0.0666 | 0.0677 |
| Item-kNN | 2.2870 | 0.5533 | 0.4316 | 0.0017 | 0.2896 |
| CF clásico | **2.1950** | 0.5756 | 0.4496 | 0.0017 | **0.3005** |
| Neural CF (regresión) | 2.2407 | 0.4100 | 0.3001 | 0.0017 | 0.2103 |
| Neural CF (ranking) | (6.5364)† | 0.5203 | 0.4147 | 0.0017 | 0.2760 |
| Two-Tower (regresión) | 2.2333 | 0.2903 | 0.2143 | 0.1131 | 0.1183 |
| Two-Tower (ranking) | (5.1592)† | 0.6080 | 0.4984 | **0.1995** | 0.2596 |
| **ROUTER** | 2.1950 | **0.6177** | **0.5024** | 0.1549 | 0.2743 |

† RMSE no comparable: los modelos de ranking producen un score sin calibrar.
Demostrado en `04_calibracion.py` — una recalibración afín lo baja a 2.31 sin
mover una sola posición del ranking.

**Qué se movió respecto de la v6, y por qué:**

| Fila | v6 | v7 | causa |
|---|---|---|---|
| Two-Tower (rank) NDCG | 0.6055 | **0.6080** | `editorial` |
| Two-Tower (rank) hit cold | 0.1939 | **0.1995** | `editorial` |
| Two-Tower (reg) hit cold | 0.0499 | **0.1131** | categóricos (**2,3x**) |
| Two-Tower (reg) RMSE | 2.2395 | **2.2333** | categóricos |
| ROUTER NDCG | 0.6125 | **0.6177** | fin del drift de `epochs` |
| ROUTER Recall | 0.4994 | **0.5024** | fin del drift de `epochs` |

Las cinco filas restantes no cambiaron. **El orden de los modelos sigue siendo
el mismo en todas las métricas.**

## H1: la significancia por usuario llega a 9/10 seeds

Multi-seed de 10 seeds, CF vs Two-Tower, Wilcoxon **pareado por usuario**:

| | v5 | v6 | **v7** |
|---|---|---|---|
| NDCG@10 CF | 0.5759 | 0.5759 | 0.5759 ± 0.0024 |
| NDCG@10 Two-Tower | 0.5967 | 0.6058 | **0.6090 ± 0.0049** |
| Δ NDCG | +0.0207 | +0.0299 | **+0.0331** |
| seeds con TT > CF | 10/10 | 10/10 | 10/10 |
| **Wilcoxon por usuario p<0.05** | **3/10** | **8/10** | **9/10** |
| Recall@10 CF / TT | 0.4489 / 0.4921 | 0.4489 / 0.4987 | 0.4489 / **0.5025** |
| Recall por usuario | 10/10 | 10/10 | 10/10 |
| hit cold | 137x | 119x | **123x** |

El único seed que no alcanza significancia es el 42 (p=0.097), con el
Two-Tower igualmente por delante en la media. Entre medias de seed: wilcoxon
p=0.00195 (el mínimo posible con n=10), t-test p=6,2e-09.

**La trayectoria 3/10 → 8/10 → 9/10 importa tanto como el número final**, y
conviene poder sostenerla: los tres saltos vienen de decisiones tomadas
íntegramente en validación (`epochs=10`, `editorial`, y sincronizar el router
con la config final). En ningún momento se usó `test` para elegir nada — test
se re-evalúa cuando cambia la configuración, pero nunca la determina. Esa
distinción es la que hay que poder defender, y el hecho de que `experimentos/`
reproduzca cada decisión desde `config_final.py` es lo que la respalda.

**Enunciado citable de H1.** *Bajo el protocolo de 100 negativos sampleados, el
Two-Tower supera a CF clásico en NDCG@10 (+0.0331) y Recall@10 (+0.0536) en
10/10 seeds, con significancia por usuario en 9/10 y 10/10 seeds
respectivamente, y multiplica por 123 el hit rate en ítems cold-start.* Sigue
en pie la salvedad del protocolo: bajo catálogo completo la comparación de
NDCG se invierte a favor de CF, y lo único robusto a ambos protocolos es la
ventaja del router.


---

# Métricas completas: los 9 modelos, dos protocolos (2026-09-15)

`experimentos/09_metricas_completas.py`. Hasta ahora la tabla maestra reportaba
5 métricas y las beyond-accuracy vivían en un script suelto que nunca quedó
guardado (los números estaban en este archivo, el código no). Ahora todas están
implementadas en `src/evaluation/metrics.py`, con 6 tests de casos con respuesta
conocida a mano, y son reproducibles.

## Protocolo A — 100 negativos sampleados (3 seeds)

| Modelo | RMSE | MAE | NDCG@10 | Recall@10 | Prec@10 | HitRate@10 | MAP@10 | MRR |
|---|---|---|---|---|---|---|---|---|
| Popularidad | 2.2363 | 1.5828 | 0.4582 | 0.3304 | 0.3588 | 0.8337 | 0.3808 | 0.6601 |
| Content-based | 2.2388 | 1.5697 | 0.1389 | 0.1029 | 0.1369 | 0.5691 | 0.0843 | 0.2781 |
| Item-kNN | 2.2870 | 1.6044 | 0.5523 | 0.4321 | 0.4502 | 0.8770 | 0.5013 | 0.7296 |
| CF clásico | **2.1951** | **1.5206** | 0.5760 | 0.4493 | 0.4675 | 0.8838 | 0.5320 | 0.7461 |
| Neural CF (reg) | 2.2394 | 1.5676 | 0.4071 | 0.2997 | 0.3272 | 0.8189 | 0.3223 | 0.6022 |
| Neural CF (rank) | (6.5250)† | (5.5523)† | 0.5198 | 0.4132 | 0.4285 | 0.8732 | 0.4598 | 0.7034 |
| Two-Tower (reg) | 2.2318 | 1.5498 | 0.2897 | 0.2132 | 0.2381 | 0.7464 | 0.2033 | 0.4829 |
| Two-Tower (rank) | (5.1471)† | (4.3877)† | 0.6076 | **0.4991** | 0.4987 | **0.9267** | 0.5651 | 0.7673 |
| **ROUTER** | **2.1951** | **1.5206** | **0.6159** | 0.4985 | **0.4998** | 0.9233 | **0.5727** | **0.7748** |

El router gana también en las métricas nuevas: **MAP@10 (0.5727), MRR (0.7748) y
Precision@10 (0.4998)**. MRR importa aparte porque mide la posición del PRIMER
acierto, que es lo que ve un usuario que solo mira el principio de la lista.

**La ventaja del Two-Tower CRECE con la longitud de la lista** — patrón no medido
hasta ahora:

| | k=5 | k=10 | k=20 |
|---|---|---|---|
| Recall CF | 0.3210 | 0.4493 | 0.5733 |
| Recall Two-Tower | 0.3438 | 0.4991 | **0.6838** |
| ventaja | +0.023 | +0.050 | **+0.111** |

Y **Popularidad es el único modelo cuyo NDCG BAJA al crecer k** (0.4696 → 0.4582
→ 0.4449): se lleva los aciertos fáciles en las primeras posiciones y después no
aporta nada. Es el comportamiento esperable de un ranking sin personalización, y
queda demostrado en vez de asumido.

**Cold-start en predicción de rating (nuevo).** Hasta ahora H2 se sostenía solo
con métricas de ranking. Los RMSE/MAE segmentados lo muestran también en
regresión:

| Modelo | RMSE cold | MAE cold |
|---|---|---|
| Popularidad, Item-kNN, Neural CF (reg y rank) | 2.4561 | 1.7861 |
| Content-based | **2.3469** | 1.6579 |
| Two-Tower (regresión) | 2.3678 | **1.6544** |

Los cuatro primeros dan **el mismo valor exacto hasta el cuarto decimal** porque
ninguno puede puntuar un ítem sin historia y todos caen al promedio global —
es la firma de la ausencia de capacidad, no una coincidencia. Los dos modelos
con representación de contenido son los únicos que producen una predicción real.

## Protocolo B — catálogo completo (48.868 ítems, seed 42)

Único protocolo donde las beyond-accuracy tienen sentido: con 100 negativos la
cobertura queda acotada por construcción.

| Modelo | NDCG@10 | Recall@10 | Cobertura | Gini | Novedad | Diversidad | Serendipia |
|---|---|---|---|---|---|---|---|
| Popularidad | 0.0197 | 0.0162 | 0.12% | 0.9997 | 8.79 | 0.6694 | **0.0000** |
| Content-based | 0.0005 | 0.0003 | 3.29% | 0.9897 | **17.96** | **0.7524** | 0.0007 |
| Item-kNN | 0.0260 | 0.0196 | 1.42% | 0.9975 | 9.48 | 0.6306 | 0.0182 |
| CF clásico | 0.0260 | 0.0203 | 1.04% | 0.9971 | 9.59 | 0.6269 | 0.0170 |
| Neural CF (reg) | 0.0093 | 0.0071 | 0.08% | 0.9998 | 11.08 | 0.6351 | 0.0056 |
| Neural CF (rank) | 0.0187 | 0.0123 | 0.85% | 0.9985 | 9.01 | 0.6568 | 0.0109 |
| Two-Tower (reg) | 0.0121 | 0.0079 | **5.19%** | **0.9805** | 14.65 | 0.6312 | 0.0077 |
| Two-Tower (rank) | 0.0238 | 0.0164 | 4.59% | 0.9813 | 11.86 | 0.6299 | 0.0220 |
| **ROUTER** | **0.0312** | **0.0243** | 1.55% | 0.9963 | 10.10 | 0.6298 | **0.0221** |

### Serendipia: el Two-Tower y el router encuentran lo que Popularidad no

Definición de Ge, Delgado-Battenfeld & Jannach (RecSys 2010): fracción del top-k
que es **relevante Y además inesperada**, con Popularidad como modelo primitivo.

**Popularidad da exactamente 0.0000**, como corresponde por construcción (es el
primitivo, se cancela consigo misma) — sirve de verificación de que la métrica
está bien implementada. Y el resultado: **ROUTER 0.0221 y Two-Tower 0.0220
superan a CF (0.0170) en un 30%**. No es solo que acierten más; los aciertos que
suman son los que el usuario no habría conseguido sin el sistema, que es
exactamente lo que justifica que el sistema exista.

### Content-based: por qué la novedad sola no significa nada

Content-based tiene la **novedad más alta (17.96, el doble que CF)** y la
**diversidad intra-lista más alta (0.7524)** de toda la tabla, con un NDCG de
**0.0005** — es decir, maximizó dos métricas beyond-accuracy recomendando libros
oscuros prácticamente al azar. **La serendipia lo detecta (0.0007)** justamente
porque exige relevancia además de sorpresa.

Esto es el argumento empírico de por qué las beyond-accuracy nunca se reportan
solas y por qué la serendipia es la métrica correcta del conjunto: novedad,
cobertura y Gini se pueden maximizar degradando el sistema; la serendipia no.

### La inversión de H1 se achicó, y el router gana igual

| | medición anterior | ahora |
|---|---|---|
| CF full-catalog | 0.0277 | 0.0260 |
| Two-Tower full-catalog | 0.0183 | **0.0238** |
| desventaja del TT | −34% | **−8%** |
| ROUTER | 0.0306 | **0.0312** |

**La inversión persiste y hay que reportarla**, pero dejó de ser un abismo: las
mejoras acumuladas (autor, editorial, epochs=10) cerraron casi tres cuartos de
la brecha bajo el protocolo desfavorable. Y el **ROUTER supera a CF por 20%
(0.0312 vs 0.0260) en catálogo completo**, además de ganar bajo el protocolo
sampleado: sigue siendo la única configuración robusta a la elección de
protocolo, ahora con más margen.

### Diversidad intra-lista: la métrica que no discrimina

Los valores van de 0.6269 a 0.6694 para ocho de los nueve modelos — el único que
se despega es Content-based (0.7524), y por las razones equivocadas. Se reporta
por completitud, pero **no separa modelos en este dataset** y no conviene
apoyar ninguna conclusión en ella.


---

# Significancia del router: tres correcciones a afirmaciones previas (2026-09-16)

`experimentos/10_router_pareado.py`. Existe porque la afirmación central de la
tesis —que el router supera a los DOS modelos que combina— se apoyaba en
`resultados/router_v5_comun.csv`, del 2026-09-09, que (a) lo generó un script
suelto nunca guardado, o sea que no era reproducible, y (b) tenía el router con
el bug de `epochs=5` en su Two-Tower interno.

Al re-medirlo con el router corregido, **tres afirmaciones previas no
sobreviven**. Las tres tienen la misma causa: el Two-Tower mejoró (autor,
editorial, epochs=10) y eso comprimió las diferencias que dependían de que
fuera débil.

## A) Protocolo sampleado, 5 seeds, Wilcoxon por usuario

| Modelo | NDCG@10 | Recall@10 |
|---|---|---|
| CF clásico | 0.5756 ± 0.0013 | 0.4496 |
| Two-Tower | 0.6094 ± 0.0056 | 0.5011 |
| **ROUTER** | **0.6167 ± 0.0015** | **0.5012** |
| fusión (control) | 0.5815 ± 0.0049 | 0.4595 |

| Comparación | Δ NDCG | seeds significativos |
|---|---|---|
| ROUTER vs CF | **+0.0411** | **5/5** |
| ROUTER vs Two-Tower | +0.0073 | **1/5** |
| ROUTER vs CF (recall) | +0.0515 | 5/5 |
| ROUTER vs Two-Tower (recall) | **+0.0001** | 1/5 |

### Corrección 1: el router NO supera al Two-Tower bajo el protocolo sampleado

La ventaja en NDCG es consistente en dirección (5/5 seeds a favor) pero
**significativa por usuario en solo 1/5**, y en Recall la diferencia es
**+0.0001**: están empatados. La versión anterior de esta afirmación —"el router
gana a los dos, Wilcoxon por usuario significativo en 5/5"— venía de la corrida
del 2026-09-09 con el Two-Tower subentrenado, y **no se sostiene**.

Lo que sí se sostiene con holgura es la comparación contra CF: +0.0411 de NDCG,
5/5 seeds, p entre 6e-19 y 6e-17.

### Corrección 2: el control de fusión ya no falla, hay que reformularlo

El control mide qué pasa si en vez de CONMUTAR por segmento se PROMEDIAN los
percentiles de ambos modelos. Antes la fusión no le ganaba a CF, y eso atribuía
limpiamente la ganancia a la conmutación. Ahora **sí le gana**: +0.0059,
significativo en 3/5 seeds.

La atribución sobrevive, pero cuantitativa en vez de binaria:

```
ganancia del router sobre CF:   +0.0411
ganancia de la fusión sobre CF: +0.0059   (14%)
=> conmutar aporta 7 veces más que ensamblar
```

Es una conclusión mejor que la anterior porque descompone en vez de afirmar un
absoluto, pero **la frase "la fusión no le gana a CF" hay que sacarla**: con un
Two-Tower más fuerte, promediar los dos rankings también mejora.

## B) Catálogo completo, Wilcoxon por usuario (seed 42)

Hasta ahora este protocolo no tenía ningún test: la frase "el router gana bajo
los dos protocolos" se apoyaba, en esta mitad, en un número suelto.

| Comparación | valores | p | veredicto |
|---|---|---|---|
| ROUTER vs CF | 0.0312 vs 0.0260 | **1.33e-05** | significativo |
| ROUTER vs Two-Tower | 0.0312 vs 0.0248 | **0.0172** | significativo |
| **CF vs Two-Tower** | 0.0260 vs 0.0248 | **0.495** | **NO significativo** |

### Corrección 3: bajo catálogo completo no hay inversión, hay empate

`p=0.495`. CF y el Two-Tower son **estadísticamente indistinguibles** en
catálogo completo. Las mediciones anteriores daban una inversión a favor de CF
con p=0.011-0.034, pero eran con el Two-Tower más débil; al mejorarlo, la brecha
cayó a 0.0012 y el test dejó de detectarla.

**Cómo hay que enunciar la dependencia del protocolo a partir de ahora:** no es
*"el protocolo da vuelta el ganador"* sino *"el protocolo hace desaparecer la
ventaja"*. Bajo negativos sampleados el Two-Tower supera a CF (9/10 seeds
significativo por usuario); bajo catálogo completo empatan. Sigue siendo
dependencia del protocolo, y sigue siendo el punto de Krichene & Rendle, pero
es menos dramático de lo que se venía afirmando y hay que decirlo así.

## Enunciado honesto del router, para el Cap. 6

> Bajo el protocolo sampleado, el Two-Tower y el router están empatados y ambos
> superan a CF clásico. Bajo catálogo completo, el router supera a los dos, y CF
> y el Two-Tower empatan. **El router es el único modelo que nunca es superado,
> y el único que gana algo bajo ambos protocolos.**

Sigue siendo el mejor de la tabla y sigue siendo defendible como aporte, pero ya
no corresponde decir "le gana a los dos claramente".

**Observación mecánica que vale la pena reportar:** la ganancia del router vive
en la brecha entre sus dos componentes. A medida que el Two-Tower mejoró, esa
brecha se achicó y con ella el margen del router (de +0.0166 a +0.0073 en NDCG,
y a +0.0001 en Recall). Es coherente con la naturaleza de un conmutador: si un
componente domina en casi todo el rango, no queda mucho que arbitrar. Y es la
razón por la que hay que re-verificar el umbral con el Two-Tower actual.

## Nota sobre la tabla única

`09_metricas_completas.py --seeds 5` reproduce **exactamente** los valores de la
tabla maestra (Popularidad 0.4581, CF 0.5756, Two-Tower 0.6080, ROUTER 0.6177),
con 9 métricas adicionales. Deja de haber "tres tablas": hay una tabla del
protocolo sampleado y otra del catálogo completo, que responden preguntas
distintas.

**Reparto del test según el umbral del router** (dato útil para explicar qué
hace el modelo): con `umbral=10`, el Two-Tower atiende el **86,7% de los libros**
pero solo el **53,1% de las filas de test**. La diferencia es la cola larga:
muchísimos libros con poca evidencia, pocos libros con muchísima. El router
parte el test casi por la mitad.


---

## Auditoría completa de los experimentos (2026-09-16)

Revisión sistemática de los 11 scripts de `experimentos/` y de los artefactos
que generan. **Verificado sin problemas:** todos los scripts cargan datos por
`config_final.cargar_datos()`; la separación validación/test se respeta sin
excepciones (03, 05, 06, 07, 08 y 11 sobre validation; 01, 02, 04, 09 y 10 sobre
test); `criticas_variant="tune"` está en todos los que corren sobre validation;
las 15 llamadas a `evaluate()` pasan `train=train` (el fix que excluye del pool
de negativos lo que el lector ya leyó); no queda ni un hiperparámetro escrito a
mano fuera de `config_final`; `experiment.py` delega correctamente; 16 tests en
verde.

**Seis hallazgos, dos con consecuencia:**

**(1) `06_hiperparametros_nunca_tuneados.py` corrió SIN `editorial`.** La cola
lo arrancó automáticamente al terminar el 05, antes de que se adoptara la
feature. Se confirma por coincidencia exacta: su "config actual" da 0.4192, el
mismo valor que la base pre-editorial del 05 en seed 42 (la versión con
editorial da 0.4211). El barrido de los 16 hiperparámetros quedó medido
alrededor de una configuración que ya no es la final.

La conclusión general ("ninguno supera el ruido") es poco probable que se dé
vuelta, pero **`cat_dim` sí puede cambiar**: con dos categóricos en vez de uno
el bloque concatenado duplica su tamaño, así que el óptimo de esa dimensión no
tiene por qué ser el mismo. Y es el experimento que respalda la afirmación de
que el Two-Tower **no** estaba subtuneado, que es una afirmación de titular:
corresponde que esté medida sobre la configuración final. Se re-corre.

**(2) `revalidacion_negativos.csv` fue sobrescrito por una corrida parcial.** La
re-corrida de `solo-ID` con `--solo` escribía al mismo archivo que la corrida
completa y lo dejó con 3 filas. Los resultados de solo-contenido, torre de
usuario e híbrido sobrevivían sólo en el log de la consola. Es exactamente el
modo de falla que `experimentos/` existe para eliminar. Corregido: una corrida
parcial escribe ahora a `revalidacion_negativos_parcial.csv`. Se re-corre el 07
completo.

**(3) Docstring desactualizado en `02_h1_multiseed.py`:** enumeraba una
configuración (`content_source=ambos`, sin `autor` ni `editorial`, epochs=5) que
dejó de ser la vigente, mientras el código ya leía la correcta de
`config_final`. Documentación mintiendo sobre código correcto — el modo de falla
más difícil de detectar, porque nada se rompe. Corregido: el docstring ya no
enumera configuración, remite a `config_final`.

**(4) Afirmaciones superadas sin marcar.** Cuatro pasajes de entradas anteriores
quedaron contradichos por las correcciones del 2026-09-16 (el control de fusión,
el "5/5 contra ambos", la inversión con p=0.034). Marcados en el lugar con
`[SUPERADO 2026-09-16]` en vez de reescribirlos, para que la bitácora conserve
qué se creía en cada momento.

**(5) `tabla_maestra.csv` quedó redundante:** `metricas_completas_sampleado.csv`
con 5 seeds reproduce sus valores exactos y agrega 9 métricas. La tabla maestra
se mantiene porque `01_tabla_maestra.py` es más rápido de correr como chequeo,
pero la tabla del capítulo sale de la unificada.

**(6) `router_v5_comun.csv` (2026-09-09) es obsoleto:** router con el bug de
`epochs=5`, y generado por un script que no existe. Reemplazado por
`router_pareado_sampleado.csv`. Se conserva sólo como registro histórico; **no
citar sus números.**


---

## Re-barrido del umbral del router (2026-09-16)

`experimentos/11_umbral_router.py`, 3 seeds sobre validación. El `umbral=10` se
había elegido el 2026-09-09, con un Two-Tower más débil (sin `autor`, sin
`editorial`, epochs=5). Si el componente frío mejora, el punto de corte óptimo
debería correrse hacia arriba — conviene cederle más rango del catálogo.

| umbral | NDCG@10 | Recall@10 | hit cold | hit warm |
|---|---|---|---|---|
| CF solo | 0.4041 | 0.3146 | 0.0114 | **0.2437** |
| 0 | 0.4262 | 0.3460 | 0.1306 | 0.2195 |
| 5 | 0.4266 | 0.3486 | 0.1310 | 0.2197 |
| **10 (actual)** | 0.4269 | 0.3507 | 0.1330 | 0.2195 |
| 20 | 0.4286 | 0.3526 | 0.1370 | 0.2185 |
| **30 (máximo)** | **0.4290** | **0.3535** | 0.1402 | 0.2173 |
| 50 | 0.4266 | 0.3512 | 0.1455 | 0.2151 |
| 100 | 0.4209 | 0.3479 | 0.1565 | 0.2106 |
| 300 | 0.4205 | 0.3473 | 0.1650 | 0.2074 |
| Two-Tower solo | 0.4190 | 0.3483 | **0.1689** | 0.2063 |

**El óptimo sí se movió de 10 a 30, en la dirección predicha, pero por +0.0021:
dentro del ruido (~0.003). No se adopta; `umbral=10` se sostiene.**

### La curva se comporta como tiene que comportarse

Sube desde cerca de CF, alcanza un máximo intermedio y con umbral alto
**converge al Two-Tower solo** (0.4205 en 300 contra 0.4190 del Two-Tower puro).
Eso confirma empíricamente que el router es un continuo entre sus dos
componentes y no un tercer modelo con comportamiento propio: los dos extremos
del barrido reproducen a cada componente por separado.

### El umbral es una perilla limpia del trade-off

`hit_cold` crece monótonamente con el umbral (0.1306 → 0.1650) y `hit_warm`
decrece monótonamente (0.2195 → 0.2074), mientras el NDCG se mantiene casi plano
entre 0 y 50. **No es un hiperparámetro frágil que haya que calibrar con
precisión: es un control de diseño.** Un operador puede elegir la cobertura de
cold-start que necesite y pagar muy poco en precisión agregada dentro de un
rango amplio.

### Hallazgo principal: el 89% de la ganancia está en la regla más simple

```
CF solo             0.4041
umbral=0            0.4262   <- solo los ítems con CERO interacciones van al Two-Tower
mejor (umbral=30)   0.4290
```

Con `umbral=0` —la regla más simple posible, "si el libro no tiene ninguna
interacción que lo maneje el modelo de contenido"— **ya se captura el 89% de
toda la ganancia del router sobre CF** (+0.0221 de +0.0249). El ajuste fino del
umbral aporta el 11% restante.

**Esto fortalece el aporte en vez de debilitarlo.** La contribución no es "hay
un umbral óptimo que requiere calibración", sino "basta con enrutar los ítems
sin historia, y el resultado es robusto a dónde exactamente se ponga el corte".
Es más simple de explicar, más barato de desplegar y bastante más difícil de
atacar: no depende de haber acertado un hiperparámetro en validación.

**Cómo enunciarlo en el Cap. 6.** Reportar la curva completa, no sólo el
óptimo. Muestra tres cosas a la vez: que el método no es sensible al valor
exacto, que los extremos degeneran correctamente en cada componente, y que la
mayor parte del efecto proviene de un caso estructural (ítems sin evidencia
colaborativa) y no de un ajuste fino.


---

# Robustez temporal: el patrón replica en una ventana independiente (2026-09-16)

`experimentos/12_robustez_temporal.py`, 3 seeds. Todos los resultados del
capítulo salen de una sola ventana (train ≤2024 / test 2025+). La pregunta
obvia es si lo observado es un hallazgo o una particularidad de ese corte. Se
repite la comparación central sobre **train ≤2023 / test 2024**, con el mismo
filtro del protocolo común y **sin re-tunear** (la pregunta es si la config
elegida para la ventana original TRANSFIERE, no si existe alguna config que
funcione en 2024).

La ventana de robustez no es degenerada: **1.153 lectores de test** —más que
los 878 de la principal— y 21,1% de cold-start de ítem, comparable al 23,7%.

| Modelo | NDCG@10 | Recall@10 | hit cold | hit warm |
|---|---|---|---|---|
| CF clásico | 0.4647 | 0.4091 | 0.0060 | **0.3531** |
| Two-Tower | 0.4830 | 0.4436 | **0.2618** | 0.3090 |
| **ROUTER** | **0.4933** | **0.4486** | 0.2117 | 0.3241 |

**Los cuatro patrones replican:**

```
[REPLICA] Two-Tower supera a CF en cold-start   (0.2618 vs 0.0060, 43x)
[REPLICA] CF supera al Two-Tower en warm-start  (0.3531 vs 0.3090)
[REPLICA] Two-Tower supera a CF en NDCG         (0.4830 vs 0.4647)
[REPLICA] el router supera a CF en NDCG         (0.4933 vs 0.4647)
```

Los valores absolutos son más bajos que en la ventana principal (CF 0.4647 vs
0.5756), como corresponde entre ventanas distintas; lo que se sostiene es el
patrón relativo, que es lo que la tesis afirma.

**Y un resultado que rehabilita parcialmente al router:** en esta ventana el
router **sí** supera al Two-Tower con Wilcoxon por usuario en **3/3 seeds**,
cuando en la ventana principal era 1/5. La debilidad de esa comparación puede
ser específica de la ventana 2025 y no una propiedad general del método. La
evidencia queda mixta pero se inclina a favor, y **corresponde reportar las dos
ventanas**, no quedarse con la que conviene.

Significancia en esta ventana: TT vs CF **2/3**, ROUTER vs CF **3/3**,
ROUTER vs TT **3/3**.

---

# Intervalos de confianza y cold-start de LECTOR (2026-09-16)

`experimentos/13_intervalos_y_segmentos.py`, seed 42, bootstrap de 10.000
remuestreos sobre los 878 lectores de test.

## A) Intervalos de confianza al 95%

Hasta ahora todo se reportaba con p-valores ("significativo en 9/10 seeds"). Un
p-valor dice si la diferencia se distingue de cero, no cuánto vale ni con cuánta
incertidumbre.

| Comparación | NDCG@10 [IC 95%] | Recall@10 [IC 95%] |
|---|---|---|
| Two-Tower − CF | +0.0229 [+0.0091, +0.0368] | +0.0432 [+0.0274, +0.0599] |
| ROUTER − CF | +0.0372 [+0.0287, +0.0458] | +0.0490 [+0.0364, +0.0624] |
| **ROUTER − Two-Tower** | +0.0142 [+0.0048, +0.0236] | **+0.0059 [−0.0046, +0.0163]** |
| CF − Popularidad | +0.1230 [+0.1068, +0.1396] | +0.1226 [+0.1052, +0.1404] |
| Two-Tower − Popularidad | +0.1459 [+0.1263, +0.1657] | +0.1657 [+0.1439, +0.1878] |

El Recall del router contra el Two-Tower **incluye el cero**: no es
distinguible.

### Advertencia metodológica, importante para no sobreinterpretar

Este bootstrap remuestrea **usuarios** sobre **un solo seed**. Responde "si me
hubieran tocado otros lectores, ¿se mantendría la diferencia?" — pero **no**
responde "si volviera a entrenar, ¿se mantendría?". Y son dos fuentes de
incertidumbre distintas:

- **Muestreo de usuarios** → lo captura el bootstrap.
- **Aleatoriedad del entrenamiento** → lo captura el multi-seed.

Para la comparación router-vs-Two-Tower, el multi-seed mostró significancia en
solo 1/5 seeds, o sea que **ahí domina el ruido de entrenamiento**. Por lo
tanto el intervalo de NDCG que no cruza cero **subestima la incertidumbre
real**. Hay que reportar las dos cosas y decir explícitamente cuál mide qué;
presentar solo el IC sería más preciso en apariencia y menos honesto.

## B) Cold-start de LECTOR — el eje que faltaba

Toda la tesis mide cold-start de ÍTEM. El de LECTOR nunca se había medido.
NDCG@10 por historial del lector en train:

| historial | n | Popularidad | CF | Two-Tower | ROUTER |
|---|---|---|---|---|---|
| **0** | 14 | **0.6899** | 0.1602 | 0.1602 | 0.1602 |
| 1-5 | 60 | 0.3778 | 0.4698 | 0.4872 | **0.4960** |
| 6-20 | 103 | 0.4241 | 0.5578 | 0.5806 | **0.6023** |
| 21-100 | 304 | 0.4424 | 0.5844 | 0.5994 | **0.6163** |
| 101+ | 397 | 0.4755 | 0.6088 | 0.6395 | **0.6510** |

**Para un lector sin historial, Popularidad gana por goleada (0.6899 vs
0.1602), y CF, Two-Tower y router dan el mismo valor exacto** — ninguno puede
representar a un usuario que nunca vio, y los tres caen al mismo fallback. Esa
identidad hasta el cuarto decimal es, otra vez, la firma de una capacidad
ausente, no una coincidencia.

Y el espejo es perfecto: **Popularidad es el único modelo cuyo NDCG BAJA al
crecer el historial** (0.6899 → 0.4755), mientras los otros tres suben ~0.48.

**Con esto el cuadro de especialización queda completo y honesto:**

- **ítem frío** → gana el Two-Tower, con una brecha enorme (H2)
- **lector frío** → **ningún modelo personalizado sirve; la respuesta correcta
  es popularidad**

Lo segundo es un límite real del trabajo, bien medido, y conviene apropiárselo
en el capítulo antes de que lo señale un jurado. Sugiere además la extensión
natural: el router conmuta hoy por temperatura del ÍTEM; podría conmutar también
por temperatura del LECTOR, enviando a Popularidad los lectores nuevos. Con 14
usuarios en test no movería la métrica agregada, pero es la respuesta de
ingeniería correcta y vale como trabajo futuro.

**Salvedad de tamaño:** el segmento de historial 0 tiene 14 lectores. El
mecanismo es estructural (ningún modelo colaborativo puede puntuar un usuario
desconocido), pero el valor puntual 0.6899 está medido sobre pocos casos y no
conviene citarlo con precisión de cuatro decimales.

---

# Re-corrida del barrido de hiperparámetros sobre la config final (2026-09-16)

`06_hiperparametros_nunca_tuneados.py` había corrido sin `editorial` (la cola lo
arrancó antes de que se adoptara la feature). Re-corrido sobre la configuración
final, la conclusión **se mantiene: ninguna variante se adopta**.

Pero el detalle de cómo se mantiene es lo interesante. **`cat_dim=64` sí superó
el ruido en el barrido de un seed (+0.0056)** — exactamente el parámetro que se
había anticipado que podía darse vuelta, porque con dos categóricos en lugar de
uno el bloque concatenado duplica su tamaño. La confirmación con 3 seeds lo
descartó:

```
cat_dim=64  seed 42: +0.0045   seed 1: -0.0010   seed 2: -0.0000
            delta medio +0.0011, gana 1/3 seeds  ->  no adoptar
```

**El paso de confirmación hizo exactamente su trabajo**: un resultado de un solo
seed que parecía real resultó ser ruido. Vale reportarlo así en el capítulo —
muestra que el criterio de adopción no es "el número subió" sino "el número sube
de forma reproducible", que es la diferencia entre tunear y sobreajustar a
validación.

El resto de los 15 puntos del barrido siguen dentro del ruido o peor, con el
mismo ordenamiento que antes (`lr_schedule` y `batch_size=16384` los peores).
**La afirmación "el Two-Tower no estaba subtuneado" queda ahora medida sobre la
configuración final**, que era el reparo.

`07_revalidacion_negativos.py` re-corrido completo: el CSV quedó reconstruido
con las 10 configuraciones y los valores son idénticos a los ya reportados (ese
script ya había corrido con `editorial`).


---

# Costo computacional de los nueve modelos (2026-09-16)

`experimentos/14_costo_computacional.py`. El capítulo comparaba nueve modelos
por precisión sin decir nada de lo que cuestan, que es la primera pregunta de
quien quiera desplegarlos. La inferencia se mide sobre el **catálogo completo**
(48.868 ítems), que es el escenario real: un sistema desplegado no tiene 100
candidatos preseleccionados.

| Modelo | entrenamiento | inferencia | parámetros propios | externos |
|---|---|---|---|---|
| Popularidad | 0.1 s | 27.8 ms | 92.098 | — |
| Content-based | 7.1 s | 106.5 ms | 914.580 | 37,6 M |
| **Item-kNN** | 24.1 s | 99.2 ms | **42.810.665** | — |
| CF clásico | 2.6 s | 73.1 ms | 1.758.289 | — |
| Neural CF (reg) | 20.8 s | 97.0 ms | 2.729.313 | — |
| Neural CF (rank) | 25.2 s | 95.8 ms | 2.729.313 | — |
| Two-Tower (reg) | 42.6 s | **33.2 ms** | 12.802.304 | 38,5 M |
| Two-Tower (rank) | 287.4 s | **34.3 ms** | 12.802.304 | 38,5 M |
| ROUTER | 292.2 s | 167.9 ms | 14.560.593 | 38,5 M |

"Externos" son los embeddings pre-entrenados de sentence-transformers: costo de
memoria real al desplegar, pero no capacidad aprendida por el modelo. Se
reportan aparte para no atribuirle al Two-Tower 38 M de parámetros que vienen de
un modelo de lenguaje de terceros.

## Tres observaciones que el capítulo no tenía

**1. El Two-Tower infiere MÁS BARATO que CF** (34.3 ms contra 73.1 ms, 0.5x).
Precomputa los embeddings de ítem, así que puntuar el catálogo entero es un solo
producto matriz-vector. **Todo su costo está en el entrenamiento** (111x CF),
que se paga una vez y offline. Para un servicio, el costo que importa es el de
inferencia — y ahí el modelo "caro" es el más barato de los dos.

**2. Item-kNN es el modelo más pesado de la tabla: 42,8 M de valores
almacenados, 24,3x CF y 3,3x los parámetros aprendidos del Two-Tower.** Guarda
la matriz de similitud ítem-ítem completa; no comprime los datos, los indexa.
Es un matiz que conviene reportar porque item-kNN se presenta habitualmente
—incluso en la crítica de Dacrema et al.— como la baseline simple y barata:
es simple conceptualmente y barata de entrenar, pero es la más cara de sostener
en memoria.

**3. El objetivo de ranking cuesta 6,7x más que el de regresión en el mismo
Two-Tower** (287.4 s contra 42.6 s). Es esperable y explicable: la variante de
ranking es list-wise con `n_negativos=8`, así que cada fila de entrenamiento se
convierte en 9 candidatos a puntuar. El objetivo no solo cambia la calidad (ver
"el objetivo explica el 87,8% de la brecha"), también cambia el costo un orden
de magnitud.

## La recomendación de despliegue, cruzando costo con significancia

```
Two-Tower (rank)   +0.0324 de NDCG sobre CF   111x entrenamiento   0.5x inferencia
ROUTER             +0.0421 de NDCG sobre CF   113x entrenamiento   2.3x inferencia
```

El router paga **2,3x de inferencia** —corre los dos modelos en cada request—
para ganar +0.0097 sobre el Two-Tower solo. Y ese +0.0097 es exactamente la
diferencia que **no resulta distinguible** en la ventana principal (significativa
en 1/5 seeds; el IC del Recall incluye el cero).

**Cruzando ambos experimentos, la recomendación de ingeniería es:**

> Si el sistema rankea un conjunto pre-filtrado de candidatos, **el Two-Tower
> solo es la mejor opción**: casi toda la ganancia, con inferencia más barata
> que la propia baseline. Si rankea el catálogo completo —el escenario realista—
> **el router justifica su costo**, porque ahí sí supera al Two-Tower de forma
> significativa (p=0.017), igual que en la ventana de robustez 2024 (3/3 seeds).

Ninguno de los dos experimentos daba esta conclusión por separado. Y es el tipo
de resultado que conviene al Cap. 6: no "mi modelo gana", sino "acá está el
trade-off y acá está bajo qué condiciones conviene cada uno".

**Advertencia obligatoria al reportar estas cifras:** son de una sola máquina
(CPU, 8 hilos, sin GPU) y de implementaciones no optimizadas para producción —un
Two-Tower real precomputa embeddings y resuelve la búsqueda con un índice ANN,
no con un producto punto contra todo el catálogo. Sirven para comparar órdenes
de magnitud entre modelos, no como cifras de referencia absolutas.


---

## Por qué el NDCG de validación es mucho menor que el de test (2026-09-16)

Discrepancia que salta a la vista al poner las dos tablas juntas: el Two-Tower da
**0.4190 en validación y 0.6080 en test**. No es un error ni una degradación: son
**poblaciones de lectores distintas**, y el desglose lo cuantifica.

| | validación | test |
|---|---|---|
| entrenamiento | 426.455 filas | 457.290 filas |
| evaluación | 30.835 filas | 17.867 filas |
| lectores evaluados | 1.738 | 878 |
| **lectores SIN historial** | **36,5%** | **1,6%** |
| historial mediano del lector | 16 | 88 |
| positivos por lector (mediana) | 5 | 9 |
| **cold-start de ÍTEM** | **23,7%** | **23,8%** |

Aplicando a la composición de lectores de validación los valores de NDCG por
segmento medidos en test:

```
NDCG esperado en validación por la sola composición de lectores:  0.4394
NDCG observado en validación:                                     0.4190
NDCG observado en test:                                           0.6080
```

**La composición de lectores explica el 89% de la brecha** (0.1686 de 0.1890). El
resto corresponde a que `train_tune` tiene un 7% menos de datos de
entrenamiento.

**Causa estructural.** `train_tune` corta en 2022 y validación cubre 2023-24, de
modo que incluye a todos los lectores que se incorporaron en esos dos años —
para los cuales el modelo no tiene ninguna señal. Test cubre 2025+ con
entrenamiento hasta 2024, y allí solo quedan los 878 lectores de larga data que
siguieron puntuando. Validación no está peor medida: evalúa una población más
difícil.

### Consecuencia 1: los valores absolutos no son comparables entre splits

Solo son válidas las comparaciones **dentro** de cada partición. Por eso las
ablaciones se reportan como diferencias (−0.0169 del autor, +0.0040 de
editorial) y nunca como valores absolutos junto a la tabla maestra. Conviene
enunciarlo explícitamente en el Cap. 6: cualquier lector nota que 0.42 no es
0.61 y va a preguntar.

### Consecuencia 2: el reparo sobre la selección de hiperparámetros, y su respuesta

Objeción legítima: si los hiperparámetros se eligieron sobre una partición con
36,5% de lectores fríos, ¿la configuración no quedó optimizada para una
población que no es la de test?

La respuesta está en los números de arriba: **el desajuste ocurre en el eje del
LECTOR, y ninguna feature de ese eje fue adoptada** — las dos que se probaron
(perfil de contenido de los ítems puntuados, y texto propio del lector) dieron
negativas. En el eje del ÍTEM, donde viven **todas** las features adoptadas
(resumen, género, autor, editorial), las dos particiones son prácticamente
idénticas: **23,7% contra 23,8% de cold-start**.

Es decir: la presión de selección sobre lo que efectivamente se adoptó sí era
representativa del escenario de test. Y la ventana de robustez 2024 confirma de
forma independiente que la configuración transfiere.

**Cómo reportarlo.** Este desglose va en el capítulo de metodología, no escondido
en un anexo: convierte una discrepancia que parece un problema en evidencia de
que se entiende de dónde viene cada número.


---

## Ablación de torres completa, sobre una sola base (2026-09-16)

`experimentos/07_revalidacion_negativos.py`, 3 seeds sobre validación. La
variante "torre de usuario con texto propio del lector" se había medido en
`05_features_nuevas.py`, cuya base es anterior a la adopción de `editorial`
(0.4149 contra 0.4190). Se movió a `07`, donde vive el resto de la ablación,
de modo que **las cinco variantes salen de una misma corrida y comparten base**.

| Variante | NDCG@10 | Recall@10 | hit frío | hit cálido |
|---|---|---|---|---|
| **Híbrida (ID + contenido)** | **0.4190** | **0.3483** | **0.1689** | 0.2063 |
| Solo ID, sin contenido | 0.3652 | 0.2881 | 0.0114 | **0.2242** |
| Solo contenido, sin ID | 0.3104 | 0.2463 | 0.1160 | 0.1672 |
| Torre de usuario = contenido de ítems | 0.3922 | 0.3268 | 0.1479 | 0.2010 |
| Torre de usuario = texto propio del lector | 0.3900 | 0.3211 | 0.1450 | 0.2003 |

**Corrección respecto de lo reportado antes.** Sobre la base vieja, el perfil de
lector con texto propio daba 0.3855 y aparecía como el peor resultado de la
tanda, por debajo del perfil con contenido de ítems (0.3922). Medido sobre la
misma base da **0.3900**, y las dos variantes quedan **empatadas dentro del
ruido** (0.0022 de diferencia).

El enunciado correcto es mejor que el anterior: *ambos enfoques del lado del
lector fallan, y fallan por igual* — −0.0268 y −0.0290 respecto de la torre
híbrida. **Dos representaciones distintas del lector produciendo el mismo
resultado negativo es evidencia más fuerte** que una siendo peor que la otra,
porque sugiere que el límite está en el eje y no en la representación elegida.

**Lección de procedimiento:** mezclar en una misma tabla filas medidas contra
bases distintas produce comparaciones que parecen válidas y no lo son. El
número absoluto de cada fila era correcto; lo incorrecto era ponerlas juntas.
La regla que queda: **una tabla, una corrida**.


---

## PENDIENTE anotado: el sentimiento como escalar, no como embedding (2026-09-17)

Idea que surge al revisar con Matt si las críticas se probaron lo suficiente.
**No ejecutada; queda anotada como la única variante de H4 que vale la pena
correr.**

**La hipótesis.** Las seis configuraciones probadas hasta ahora usan el texto de
la crítica como **vector de 768 dimensiones** (promedio, centroides por
polaridad, perfil de lector). Nunca se probó usar el **sentimiento como un
único número por libro**, que es una hipótesis distinta: puede que la señal
exista y el embedding la diluya entre 768 dimensiones de las cuales la mayoría
no habla de preferencia.

**Por qué es plausible.** La validación de H4 del 2026-08-31 midió
correlación sentimiento↔rating de **0,564 (Pearson)**, con rating promedio
monótono por etiqueta: NEG 5.64, NEU 7.04, POS 8.15. Esa señal está medida y no
se usó nunca en un modelo — solo sirvió para justificar que valía la pena
intentar con las críticas.

**Por qué las mediciones existentes la respaldan.** Todas las variantes de
críticas siguen el mismo patrón: **mejoran hit cálido y destruyen hit frío**.
Con polaridad, el hit cálido es el más alto de toda la tanda (0.2404 contra
0.2058 de la base, +17%) mientras el frío cae a 0.0114. O sea que la señal
existe y está concentrada donde el ítem tiene historia; lo que falla es el
precio que se paga por ella. Un escalar es mucho más barato que 768 dimensiones:
no puede desplazar al resumen en la representación del ítem.

**Qué NO va a resolver.** El cold-start. Ese límite es estructural y ya está
entendido: un libro frío es frío porque nada le pasó antes del corte, así que
cualquier texto sobre él es posterior — la información no existe al momento de
predecir. Esta prueba solo puede mover el rendimiento en ítems **con historia**.

**Cómo se haría.** `pysentimiento` (ya usado en la validación de H4) sobre las
críticas con par en train, agregadas por libro a un escalar; concatenado al
vector de contenido como una dimensión más, igual que el one-hot de género.
Comparar en validación con 3 semillas contra la config final.

**Prioridad:** después del resultado de la ventana de contexto (128 vs 512
tokens), que está corriendo y afecta a la misma mitad del modelo.


---

## La ventana de contexto del encoder no explica nada (2026-09-17)

`experimentos/18_ventana_de_contexto.py`, 3 seeds sobre validación.

El modelo de embeddings corre con `max_seq_length=128`, el default de
sentence-transformers para esta arquitectura. Medido sobre 3.000 resúmenes:
**el 69,6% excede ese límite y se descarta el 38,4% de los tokens.** Como
`resumen` es la fuente de contenido de la configuración final, el Two-Tower
entrena sobre texto cortado.

La limitación estaba anotada desde el 2026-09-07 y nunca se había medido. La
razón que se dio entonces —"las pruebas de vecinos más cercanos salen
coherentes"— es evidencia floja: que *Harry Potter* devuelva otros *Harry
Potter* no dice nada sobre si el 38% descartado servía para **rankear**.

El modelo es XLM-RoBERTa (pese al "mpnet" del nombre, que registra al maestro
del que se destiló) y admite 512 tokens, donde solo el 0,8% de los resúmenes
excede y se pierde el 0,6%.

| Ventana | NDCG@10 | Recall@10 | hit frío | hit cálido |
|---|---|---|---|---|
| 128 (actual) | 0.4190 | 0.3483 | **0.1689** | 0.2063 |
| 512 | **0.4201** | **0.3502** | 0.1674 | **0.2075** |

```
delta de NDCG por seed:  +0.0015  +0.0027  -0.0012
media +0.0010, gana 2/3 seeds  ->  no supera el ruido (~0.003)
```

**No se adopta.** Recuperar el 38,4% del texto no cambia el resultado.

### Por qué, y qué dice sobre el modelo

El comienzo de un resumen establece género, tono y de qué trata el libro; lo que
sigue es detalle de trama. **El detalle de trama no predice preferencia.**

Encaja con dos observaciones previas: el test de vecinos más cercanos reconoce a
nivel franquicia y género, no de argumento; y el `content_net` comprime 787
dimensiones de entrada a 64, o sea que el modelo ya descartaba casi toda la
resolución del texto — más entrada no ayuda si la señal que extrae es gruesa.

**Conclusión sobre el mecanismo:** el aporte del contenido en el Two-Tower es
*«qué tipo de libro es»*, no *«qué pasa en el libro»*. Es una afirmación sobre
cómo funciona el modelo, no una excusa por la limitación.

### Valor del resultado negativo

La limitación pasa de **pendiente sin medir** a **acotada con evidencia**: se
descarta el 38,4% del texto y verificadamente no cambia el resultado. Es una
afirmación más fuerte que la anterior, y responde por adelantado la pregunta
obvia («¿probaste con el resumen completo?»).

**Refuerza además la variante pendiente de H4** (sentimiento como escalar): si
el detalle fino del texto no aporta, la granularidad gruesa es la adecuada, y un
escalar por libro es la representación más gruesa posible.

Los embeddings de 512 quedan en `data/processed/embeddings_resumen_512.*`, en
archivos aparte de los de 128 — conservar la baseline es lo que permitió hacer
esta comparación, y sobreescribirla la habría hecho imposible sin dejar rastro.


---

## El sentimiento como escalar: la hipótesis se confirma y el costo también (2026-09-17)

`experimentos/19_sentimiento_escalar.py`, 3 seeds sobre validación. Séptima
representación de críticas probada, y la única que no las usa como vector de 768
dimensiones: polaridad del texto (P(POS) − P(NEG) vía pysentimiento, agregada
por libro bajo el filtro anti-fuga por par) más un indicador de presencia,
concatenados al vector de contenido igual que el one-hot de género.

| Config | NDCG@10 | Recall@10 | hit frío | hit cálido |
|---|---|---|---|---|
| base (config final) | **0.4190** | **0.3483** | **0.1689** | 0.2063 |
| + sentimiento escalar | 0.4135 | 0.3424 | 0.0964 | **0.2247** |

```
NDCG   por seed:  -0.0070  -0.0020  -0.0075   media -0.0055, gana 0/3
cálido por seed:  +0.0190  +0.0196  +0.0167   media +0.0184, gana 3/3
```

**La hipótesis se confirma en lo que predecía.** El hit cálido sube +0.0184 de
forma consistente en las tres semillas — **el mayor salto en cálido de las siete
representaciones probadas**, y con dos dimensiones contra las 768 de las
anteriores. La señal de preferencia que hay en el texto de las críticas es, en
efecto, esencialmente unidimensional y está donde el ítem tiene historia.

**Pero el cold-start cae 43%** (0.1689 → 0.0964) y el agregado baja. No se
adopta.

### El diagnóstico: el indicador era el problema, no la polaridad

El indicador de presencia se agregó con una justificación que parecía sólida:
sin él, un libro sin críticas tendría polaridad 0, indistinguible de "tiene
críticas y son neutras". La idea era que el modelo pudiera aprender a ignorar la
polaridad cuando no hay dato.

Lo que ocurrió es lo contrario:

```
correlación «tiene crítica» vs log(popularidad) :  0.465
popularidad mediana con tiene=1 :  4    |    con tiene=0 :  1
libros fríos con tiene=1        :  0 de 2.516  (0,0%)
```

**El indicador es un proxy de popularidad que vale cero para el 100% de los
ítems fríos.** El modelo aprendió «tiene=0 → impopular → abajo» y lo aplicó a
todos los libros nuevos. No fue la polaridad la que rompió el cold-start: fue la
columna que se agregó para protegerlo.

Es exactamente el modo de falla que se había identificado al descartar
`anio_edicion` —una variable que separa fríos de cálidos por construcción del
split y no por preferencia— construido esta vez a propósito y sin verlo.

### Qué queda

**H4 cierra con siete representaciones probadas**, incluida la más barata
posible. Y con un enunciado más preciso que "las críticas no sirven":

> El texto de las reseñas contiene señal de preferencia real y medible —mejora
> el acierto en ítems con historia en todas las representaciones probadas, hasta
> +0.0184 con la más simple— pero no hay forma de incorporarla sin pagar en
> cold-start, porque toda variable derivada de las reseñas es también un
> indicador de que el ítem tiene historia. El límite no es la representación del
> texto: es que la disponibilidad de reseñas está perfectamente confundida con
> la variable que el modelo necesita predecir.

**Variante no probada que el diagnóstico sugiere:** la polaridad SIN el
indicador. Dejaría al modelo sin forma de distinguir "sin críticas" de "críticas
neutras", pero también sin el proxy de popularidad. No se corre por ahora:
`anio_edicion`, la portada y la ponderación por rating quedaron todas fuera de
alcance por la misma razón —el trabajo experimental está cerrado— y esta tiene
el mismo perfil.


---

## Revisión de corrección del código (2026-09-21)

Tercera auditoría. Las dos anteriores miraron protocolo (splits, fugas,
semillas) y reproducibilidad (scripts, cachés, README). Esta miró **la
corrección del código modificado en la última semana**, que había pasado solo
por smoke tests.

**Verificado sin problemas:** construcción de los embeddings de ítems fríos
(reciben ceros en el lugar del ID, que es exactamente lo que el modelo vio en
el 30% de filas apagadas por `cs_drop`; los categóricos se conservan y el
índice 0 se anula); ninguna función pública de `src/` quedó sin uso; el commit
está subido y sincronizado.

### Hallazgo 1 — ningún modelo personalizado tiene fallback para lectores desconocidos

CF, Neural CF, item-kNN y Two-Tower devuelven `candidatos[:k]` ante un lector
que no vieron en entrenamiento: el orden de entrada, que el evaluador baraja.
**Es un ranking al azar.** El router lo hereda de sus dos componentes.

Es una decisión deliberada (el docstring de CF lo dice: "ninguna preferencia
posible"), pero explica dos resultados que se venían reportando sin su causa:

1. **CF, Two-Tower y router dan el mismo NDCG exacto (0.1602) en lectores sin
   historial**: devuelven literalmente la misma lista aleatoria.
2. **Popularidad gana la tabla de validación**: el 36,5% de los lectores de esa
   partición recibe un orden aleatorio de todos los demás modelos.

**No afecta las decisiones de configuración.** Para una semilla dada, el orden
barajado depende solo de (semilla, lector), así que esos lectores aportan
exactamente el mismo valor a toda configuración comparada: diluyen por igual la
señal y el ruido entre configuraciones, y el cociente entre ambos —que es lo que
decide la adopción— se conserva. Sí implica que las diferencias medidas en
validación subestiman en ~1/3 el efecto sobre los lectores con historial.

**La alternativa estándar** es un fallback por popularidad. Cambiaría todas las
tablas (en test, ~+0.008 de NDCG para cada modelo personalizado por los 14
lectores fríos; en validación, bastante más) y la discusión del cold-start de
lector. Queda como decisión pendiente, documentada en un test que habrá que
modificar si se cambia.

### Hallazgo 2 — todo el código nuevo de la semana estaba sin test

Incluido **el router, que es el aporte central de la tesis y no tenía ni un
test**. Se agregaron siete:

| Test | Qué fija |
|---|---|
| umbral alto = Two-Tower, umbral negativo = CF | el router es un continuo entre sus componentes |
| el router conmuta por popularidad en train | cada libro usa el percentil del modelo de su segmento |
| el router pide sus componentes a config_final | el bug del `epochs=5` hardcodeado |
| los `*_comun` son el filtro por embedding | la función que no existía |
| `_verificar_pares` falla si casi no matchea | el índice de críticas pre-seudonimización |
| el categórico desconocido aporta un vector nulo | columna por columna, tras el refactor a `cat_sizes` |
| el lector desconocido recibe el orden de entrada | documenta la decisión del hallazgo 1 |

### Hallazgo 3 — un test mal diseñado pasa igual con código roto

La primera versión del test de conmutación **falló sobre un router correcto**.
Resuelto a mano: el router asignaba bien el percentil del Two-Tower al libro
tibio, pero ese libro quedaba último igual, porque los otros dos sacaban el
percentil máximo — y habría quedado último también si el router hubiera usado
CF. **El test no discriminaba entre el comportamiento correcto y el roto.**

Se rediseñó para que sí discrimine, y a partir de eso se verificaron los cinco
tests que fijan comportamiento por **prueba de mutación**: se rompe el código a
propósito y se confirma que el test falla.

| Mutación introducida | ¿La detecta su test? |
|---|---|
| conmutación del router invertida | sí |
| CF construido a mano en el router | sí |
| sin anular el categórico desconocido | sí |
| sin la guarda de pares desalineados | sí |
| fallback de lector modificado | sí |

El código se restauró después de cada mutación (verificado: `git diff` sobre
`src/` vacío). **Suite: 23 tests.**

**Lección de procedimiento:** que un test pase no prueba nada sobre su utilidad.
Hay que verlo fallar sobre el código roto al menos una vez.

---

## Revisión de integridad de datos y reproducibilidad (2026-09-21)

Cuarta auditoría. Miró lo que las anteriores daban por supuesto: que la cadena
`data.db` → `data/processed` produce exactamente los archivos sobre los que
corrieron los resultados, que la seudonimización es consistente y que el
repositorio no expone datos personales.

**Prueba de punta a punta:** se corrió la cadena completa desde `data.db` y
`data_test.db` en un directorio temporal (preprocessing → splitting →
anonimizar → comunes) y se comparó archivo por archivo contra `data/processed`.
Resultado final, con los arreglos de abajo: **14 de 15 archivos idénticos**
(los ocho splits, universo, lectores, libros, interacciones e
interacciones_test) y el mapa asigna **el mismo seudónimo a 11.345 de 11.345
lectores**. La única diferencia está en el `id_lector` de 1.217 críticas de
autores que no están en ninguna tabla de interacciones, y ningún modelo las usa.

### Hallazgo 1 — la cadena desde cero no reproducía los seudónimos publicados

El mapa con el que corrió todo es una permutación con semilla 42 sobre los
lectores **en el orden de la tabla de `data.db`** (reconstruido: coinciden
11.345 de 11.345). Después, el parche de los huérfanos les dio a las 1.218
críticas de autores ausentes de `lectores` **un seudónimo por fila**
(L11345–L12562), registrado en el mapa como `(solo en criticas)`.

El código ya no hacía eso: ordenaba alfabéticamente la unión de todas las
tablas. Corrido desde cero, asignaba el mismo seudónimo a **0 de 11.345
lectores**.

Importa porque el evaluador deriva los negativos de cada lector de un hash de
su id. Medido con la misma semilla (42, protocolo muestreado), **cambiar solo
los seudónimos mueve el NDCG@10: Popularidad +0,0064, CF −0,0031**. No cambia
ninguna conclusión: equivale a sortear otra muestra de negativos, que es lo que
ya varía entre semillas, y todas las comparaciones son pareadas sobre los
mismos candidatos. Pero los dígitos publicados no se podían regenerar sin el
mapa, que no se versiona.

**Arreglo:** `anonimizar` usa el orden original. Primero van los lectores, en el
orden de la tabla; después, ordenados, los 733 autores huérfanos, con un
seudónimo por autor. Verificado con la prueba de punta a punta de arriba.

Corrige además dos afirmaciones:
- "1.218 lectores solo existían en `criticas`": son **1.218 críticas de 733
  lectores**. Por el parche por fila, `criticas.parquet` cuenta 12.418 autores
  distintos contra 11.933 reales.
- El comentario del evaluador decía que la evaluación era "invariante al orden y
  al renombrado". Es invariante al orden de las filas, **no al renombrado**.

### Hallazgo 2 — `anonimizar` no detectaba un estado mixto

Si se re-corre `preprocessing` después de seudonimizar, las tablas base
recuperan los nombres de usuario y los splits siguen en L<n>. `anonimizar`
armaba un mapa nuevo sobre la unión: la misma persona quedaba con dos
seudónimos, los joins se rompían en silencio y el mapa original se
sobreescribía. **Ahora falla** y pide regenerar la cadena desde el principio.

### Hallazgo 3 — el perfil de lector por críticas podía entrenar con ceros sin avisar

`load_user_criticas_profile` le da un vector cero al lector sin perfil. Si el
caché se construye antes de seudonimizar, no matchea ningún lector y la torre
entrena con ceros. El resultado se parecería a un empate con la base, que es
justo lo que se reportó para esa variante (0,3900 contra 0,3922).

**Verificado que no pasó:** el caché está 100% en L<n>, es posterior a la
seudonimización (09-14 contra 09-10) y cubre el 96,6% (train) y el 95,9%
(train_tune) de los lectores. Se agregó la misma guarda que
`_verificar_pares`: falla si la cobertura baja del 50%.

### Hallazgo 4 — el README tenía la cadena en un orden que no corre desde cero

`splitting --comunes` figuraba antes de los embeddings, pero lee
`embeddings_resumen_index.parquet`, así que desde cero fallaba. Además,
`anonimizar` tiene que ir antes de los embeddings, porque el perfil de lector
se indexa por `id_lector`. Orden corregido: datos → seudonimización →
embeddings → protocolo común → experimentos. También faltaban las etapas
`resumen-512` y `sentimiento` y los scripts 18 y 19.

### Hallazgo 5 — un nombre de usuario real en archivos versionados

Un nombre de usuario usado como "ejemplo" de formato de id en esta bitácora y
en un comentario y un test nuevos **es un usuario real del dataset**. Se reemplazó
por ids ficticios, verificados como inexistentes en los datos. Sigue en el
historial de git (commit `f5d00cf`). El repositorio es privado; si alguna vez
se hace público, hay que reescribir ese historial o publicar desde un
repositorio limpio.

Barrido completo de los archivos versionados contra los 12.078 ids crudos: no
queda ninguno. Hay dos coincidencias benignas en
`notebooks/criticas_sentimiento_sample.csv`: un `id_libro` que coincide con un
nombre de usuario, y una crítica pública que menciona a otro usuario en el
texto. Ese CSV no tiene `id_lector`, pero sí 5.000 textos completos de
críticas del sitio. Antes de una publicación, conviene sacarlo del repo.

### Verificado sin problemas

- Los cuatro `*_comun` son idénticos, columna por columna y dtype por dtype, al
  filtro por embedding de su split base. La verificación de
  `splitting --comunes --verificar` comparaba solo `id_libro`; ahora compara
  todo.
- El índice de `embeddings_resumen` es exactamente `libros` con resumen, en el
  mismo orden.
- `lectores.parquet` no tiene nombre, ciudad ni fecha de nacimiento. Conserva
  el `genero` del lector por decisión documentada (valor descriptivo para el
  Cap. 3), aunque hoy ningún código lo usa.
- Ningún CSV versionado tiene columna `id_lector`.
- El hallazgo del universo definido con filas posteriores a 2024 ya estaba
  registrado (2026-09-09, hallazgo 4). Se midió además que, de los 2.819 libros
  del universo sin historia en train, 2.510 son positivos de test de alguien y
  309 no aparecen en test. En validación, esos mismos 2.819 son libros "del
  futuro" (5,8% del pool de negativos); CF y Popularidad los mandan al fondo,
  mientras que para el Two-Tower son distractores fríos. Si sesga algo, es en
  contra del modelo propuesto.

### Menores

- 61 filas de `interacciones` (0,013%) tienen fecha relativa del re-scrape
  ("hace 3 meses") o texto basura y se descartan. El docstring decía "la fila".
- El 20.636 de `splitting.py` es del refresh del 08-31; con los datos finales
  son 20.794 (12.944 de 2025 y 7.850 de 2026).
- Docstrings desactualizados: el esquema de `loader.py`, "críticas todavía no
  existe" y el universo "~48.067" (es 48.868).

### Pendiente de decisión (Matt)

1. Regenerar `criticas.parquet` y el mapa con la versión reproducible (733
   seudónimos por autor en vez de 1.218 por fila). No cambia ningún resultado y
   deja `data/processed` idéntico a lo que produce la cadena.
2. `genero` del lector: usarlo en el Cap. 3 o eliminarlo (minimización de
   datos, Ley 25.326, art. 4).
3. El docstring de `anonimizar` dice que se publican las tablas seudonimizadas,
   pero `data/processed/` está en `.gitignore`. Hay que decidir si se publican
   (por ejemplo, en Zenodo) o corregir la afirmación.

**Suite: 26 tests** (3 nuevos; los dos que fijan guardas se verificaron por
mutación).

---

## Revisión de la implementación de los modelos (2026-09-21)

Pedido de Matt: revisar si los modelos están bien implementados. Se leyó el
código de cada modelo contra su formulación de referencia y, donde había una
respuesta conocida, se verificó numéricamente.

### Verificado correcto

- **Popularidad:** promedio bayesiano estándar. Un libro sin valoraciones
  recibe el prior (la media global).
- **CF clásico:** `implicit` 0.7 espera la matriz lector×libro y eso recibe (la
  orientación invertida es el error más común con esa librería). Para ids
  desconocidos, el SVD sesgado de `surprise` predice la media global más los
  sesgos conocidos; verificado numéricamente.
- **Item-kNN:** coseno con shrink, poda top-k por ítem, sin diagonal y score
  `S · r_u`: la formulación de Dacrema et al. (2019).
- **Neural CF:** NeuMF (GMF + MLP) de He et al. (2017), logits con
  `from_logits=True`, semillas fijadas.
- **Two-Tower:**
  - Las torres están bien armadas. `cs_drop` anula el id por fila sin
    reescalar, que es exactamente lo que ve un ítem frío en inferencia.
  - El camino de los ítems fríos es coherente con el entrenamiento, y los
    categóricos desconocidos aportan un vector nulo.
  - La pérdida es BPR: la suma de log(1+e^−(s⁺−s⁻)) sobre los pares, dividida
    por el largo de la lista (verificado a mano).
  - `HardNegativeMining` funciona bien, así que el eje correspondiente del 06
    es válido.
- **Router:** conmuta por popularidad en train, sin fuga. Los percentiles salen
  del ranking completo de cada submodelo, y la fusión es un control válido.
- **Métricas:**
  - NDCG graduado (ganancia lineal = rating), recall, hit, MRR y MAP.
  - Cobertura, Gini, novedad, diversidad y serendipia (Ge et al., 2010).
  - Catálogo completo: los candidatos son el universo menos lo ya leído.
- **Estadística:** Wilcoxon pareado por usuario (el mismo orden de lectores en
  ambos modelos, vía `groupby`) y bootstrap pareado remuestreando lectores.

### Hallazgo 1 — el `l2` del Two-Tower nunca tuvo efecto

`TwoTower.compute_loss` sobrescribe el de Keras y devolvía solo la pérdida
principal. En Keras 3, el que suma los términos de regularización
(`self.losses`) es el `compute_loss` base. **Verificado:** con `l2=10`, los
pesos quedan bit a bit idénticos a los de `l2=0`, en ranking y en regresión.

- El `l2=0.001` "tuneado" del Two-Tower de regresión fue una elección entre
  valores sin efecto; su propio comentario decía "ruido y mezclado por seed".
  La config pasa a `l2=0.0`, que es lo que efectivamente corrió, así que su
  fila de la tabla se reproduce igual.
- El eje `l2` del experimento 06 no probó nada.
- La config final de ranking usa `l2=0`: **la tabla principal no cambia.**

### Hallazgo 2 — el `learning_rate` del Two-Tower se ignoraba

Sin `lr_schedule`, el optimizador era el string `"adam"`, que usa la tasa por
defecto (1e-3). El eje `learning_rate` del 06 entrenó tres veces con esa tasa.
Sus tres valores (0,4209, 0,4200 y 0,4228 contra 0,4203 de la base) son en
realidad una medición del ruido entre corridas. Arreglado; con el default
(1e-3) el comportamiento es idéntico.

### Hallazgo 3 — `RemoveAccidentalHits` de keras_rs 0.2.1 no hace nada

La capa tenía que descartar el negativo sampleado que coincide con el positivo
de su fila. Tiene dos bugs de la librería:

- Su constante `SMALLEST_FLOAT` vale **+1,2e-40**: suma ±1e-40 a los logits en
  vez de hundirlos.
- `ops.take` sin `axis` compara cada fila contra el positivo de la **primera**
  fila del batch.

Verificado con un batch de juguete: el choque real no se marca y sí se marcan
celdas ajenas. Se quitó la llamada, así que el entrenamiento queda bit a bit
igual al que produjo los resultados. Lo que no se descarta es despreciable:
**88 de 3.658.320 pares (0,0024%)** en train_comun con seed 42. Como
referencia, el 0,73% de los negativos son OTRO libro leído por el mismo lector,
y eso no lo descarta ninguna implementación estándar.

### Hallazgo 4 — content-based rankeaba por rating predicho

Para ordenar usaba el promedio de los ratings del lector ponderado por
similitud y **normalizado**, es decir, una predicción de rating. La
normalización descarta *cuánto* se parece el candidato al historial y deja solo
"qué nota tienen los parecidos". Rankear por rating predicho rinde mal en top-N
(Cremonesi, Koren y Turrin, 2010). Además es inconsistente con item-kNN del
mismo repo, que rankea con la suma sin normalizar.

Contra la referencia de azar sobre el mismo protocolo (test: NDCG 0,1170,
hit frío 0,0589, hit cálido 0,0621), la versión publicada quedaba apenas
arriba (0,1402, 0,0683 y 0,0667). Con similitud al perfil del lector (el
centroide de sus libros ponderado por rating), que es el content-based
estándar, y seed 42:

| Scoring | NDCG@10 validación | NDCG@10 test |
|---|---|---|
| promedio normalizado (publicado) | 0,1220 | 0,1402 |
| similitud al perfil | 0,1705 | 0,2025 |
| suma sin normalizar | 0,1705 | 0,2025 |
| centrado en la media | 0,1384 | 0,1597 |

Sigue último en ambas tablas, así que no cambia ningún orden ni conclusión.
Queda como opción `ranking="perfil"`, con el default en lo publicado hasta
decidir si se adopta. `predict_rating` (RMSE) no cambia: para predecir rating,
el promedio normalizado es lo correcto.

### Hallazgo 5 — el `alpha` de ALS nunca estuvo en la grilla

En `implicit` 0.7, `alpha` escala la confianza (`Cui = alpha · rating`). Quedó
en 1: un rating 1 pesa lo mismo que un par no observado. Además,
`als_factors=10` era el **borde inferior** de lo probado. CF es la baseline más
fuerte, así que si estaba subtuneada, la ventaja de H1 está inflada. Queda como
parámetro `als_alpha`, con default 1.0 (lo publicado). **Resultado (abajo): no
lo estaba.**

### Menores

- **Negativos fijos:** Neural CF y el Two-Tower sortean los negativos una vez y
  los reusan en todas las épocas. He et al. los re-sortean por época.
- **Híbrido:** está fuera de la tabla y hereda el scoring por rating predicho.
- **Protocolo B:** no baraja los candidatos. Solo afecta el orden de respaldo
  de los 14 lectores sin historial, y es igual para CF, Two-Tower y router.
- **Runner YAML (`src/experiment.py`):** la semilla llega al modelo pero no al
  evaluador (los negativos siempre usan 42).
- **Hit frío/cálido:** se promedia **por ítem positivo**, no por lector. Los
  4.249 positivos fríos de test vienen de 549 lectores, pero los 20 con más
  fríos aportan el 38%. El "123×" no corre riesgo (CF rankea los fríos al
  fondo con cualquier ponderación), pero la tesis tiene que definir la métrica
  así.
- **Docstrings corregidos:** el fallback del SVD, y `crear_modelo`, que decía
  que `criticas_variant` "se resuelve solo según el split" (lo pasa cada
  script; con `resumen` es irrelevante).

### Re-validación (experimento 20, validación, seed 42 en el barrido)

**ALS — CF NO estaba subtuneada.** Se barrieron `alpha` ∈ {1, 3, 10, 30} ×
`factors` ∈ {5, 10, 20}; la config final (alpha 1, factors 10) da NDCG@10
0,4019.

- `factors=5` empeora claramente (−0,011 a −0,021), así que el 10 no era un
  borde sino el óptimo; `factors=20` empata.
- `alpha=30` empeora (−0,011 a −0,021) y `alpha=10` apenas.
- La mejor combinación (alpha 3, factors 20) da +0,0015, dentro del ruido.

La ventaja del Two-Tower en H1 no está inflada por una baseline mal tuneada.

**Two-Tower de ranking, ahora con `l2` y `learning_rate` aplicados de verdad.**
La base reproduce exactamente el 0,4203 del experimento 06.

| Config (seed 42) | NDCG@10 | hit frío | hit cálido |
|---|---|---|---|
| base (`l2=0`, lr 1e-3) | 0,4203 | 0,1689 | 0,2070 |
| `l2=1e-5` | 0,4259 | 0,1564 | 0,2124 |
| `l2=1e-4` | 0,4217 | 0,1284 | 0,2189 |
| `l2=1e-3` | 0,3675 | 0,1027 | 0,2016 |
| `learning_rate=3e-4` | 0,4071 | 0,1416 | 0,2097 |
| `learning_rate=3e-3` | 0,4180 | 0,1744 | 0,2029 |
| `learning_rate=1e-2` | 0,4122 | 0,1684 | 0,2027 |

- **`learning_rate`:** el default (1e-3) ya era el óptimo. El parámetro se
  ignoraba, pero no costó nada.
- **`l2`:** cambia hit frío por hit cálido; cuanto más fuerte, más se pierde
  en frío.
- **`l2=1e-5` se confirma 3/3** (+0,0049, +0,0043, +0,0056; media +0,0049).
  Promedio de 3 seeds: NDCG 0,4190 → 0,4239, hit frío 0,1694 → 0,1564 (−7,7%
  relativo), hit cálido 0,2059 → 0,2124.
- Por el protocolo corresponde **ADOPTARLO**, pero cambia la config del modelo
  propuesto: hay que re-correr todas las filas del Two-Tower y del router.
  Decisión de Matt.

**Two-Tower de regresión — la config se sostiene.** RMSE en validación: base
(`l2=0`) 1,8266; `1e-4` 1,8265; `1e-3` 1,9683; `1e-2` 2,3428. El `l2=0.001`
que figuraba "tuneado" habría EMPEORADO la fila si se hubiera aplicado; lo que
corrió en realidad (`l2=0`) era lo mejor.

**Content-based — `ranking="perfil"` se confirma 3/3.** Mejora media +0,0493
de NDCG@10 en validación (+0,0485, +0,0497 y +0,0498).

| | NDCG@10 | recall@10 | hit frío | hit cálido |
|---|---|---|---|---|
| validación, publicado (media de 3 seeds) | 0,1231 | 0,0953 | 0,0708 | 0,0685 |
| validación, perfil (media de 3 seeds) | 0,1725 | 0,1392 | 0,0814 | 0,0951 |
| test, publicado (seed 42) | 0,1402 | 0,1072 | 0,0683 | 0,0667 |
| test, perfil (seed 42) | 0,2025 | 0,1608 | 0,0730 | 0,1031 |

El RMSE no cambia (2,2388 en test), porque `predict_rating` es el mismo. Sigue
último en ambas tablas y ningún orden se mueve.

### Decisiones pendientes (Matt)

1. **`l2=1e-5` en el Two-Tower de ranking.** El protocolo dice adoptar
   (+0,0049, 3/3), pero cambia el modelo propuesto: hay que re-correr todas
   las filas del Two-Tower y del router (01, 02, 09–15) y los gráficos. El
   costo es −7,7% relativo de hit frío, que es el argumento del modelo.
2. **`ranking="perfil"` en content-based.** El protocolo dice adoptar
   (+0,0493, 3/3). Es barato: solo cambian las filas de content-based (01 en
   test y validación, 09, 12, 13) y los gráficos.
3. Si no se adopta alguno, hay que decirlo explícitamente en el Cap. 6, porque
   el protocolo declarado dice que se adopta lo que gana 3/3.

Nada de esto cambia una conclusión: el Two-Tower ya le ganaba a CF, y el cambio
lo mejora; content-based sigue último. Lo que sí queda invalidado son tres
afirmaciones sobre el tuning: "`l2` y `learning_rate` no superan el ruido"
(experimento 06) y "`l2=0.001` elegido contra RMSE" (config de regresión).
Ahora están medidas de verdad.

**Suite: 29 tests** (3 nuevos: `l2` en la pérdida, en ranking y en regresión, y
`learning_rate` aplicado; verificados por mutación).

---

## Variante candidata: resultados completos (2026-09-21) — DECIDIDO: se adoptan las dos (tabla v8, abajo)

Se corrieron las dos configuraciones que ganaron 3/3 en validación en el
experimento 20 (Two-Tower con `l2=1e-5`, content-based con `ranking="perfil"`)
con `CONFIG_VARIANTE=candidata`. Salida en `resultados/candidata/`; lo
publicado quedó intacto. Comparación: `experimentos/21_comparar_candidata.py`.

**Método:** la adopción se decide en VALIDACIÓN, por la regla del protocolo, y
las dos variantes ya la cumplen. Test muestra cuánto cambian las tablas; no
decide si se adopta.

### Tabla maestra — test (5 seeds)

| Modelo | NDCG@10 | recall@10 | hit frío | hit cálido |
|---|---|---|---|---|
| Content-based, publicado | 0,1391 | 0,1036 | 0,0666 | 0,0677 |
| Content-based, candidata | **0,2017** | **0,1583** | 0,0720 | **0,1038** |
| Two-Tower, publicado | 0,6080 | 0,4984 | 0,1995 | 0,2596 |
| Two-Tower, candidata | **0,6149** | **0,5081** | 0,1800 | **0,2678** |
| Router, publicado | 0,6177 | 0,5024 | 0,1549 | 0,2743 |
| Router, candidata | 0,6179 | 0,5067 | 0,1382 | 0,2792 |

### Tabla maestra — validación (3 seeds)

| Modelo | publicado | candidata |
|---|---|---|
| Content-based | 0,1231 | 0,1725 |
| Two-Tower | 0,4199 | 0,4239 |
| Router | 0,4278 | 0,4285 |
| Router − Two-Tower | +0,0079 | +0,0046 |

El orden de los 9 modelos no cambia en ninguno de los dos splits, y el
Spearman validación-test sigue en 0,750.

### H1 (10 seeds, Wilcoxon por usuario) — se fortalece

| | publicado | candidata |
|---|---|---|
| TT − CF, NDCG@10 | +0,0331 | **+0,0389** |
| seeds con p<0,05 (NDCG) | 9/10 | **10/10** |
| TT − CF, recall@10 | +0,0536 (10/10) | **+0,0605 (10/10)** |
| hit frío TT / CF | 123× | 111× |

### Router pareado (5 seeds) — deja de separarse del Two-Tower

| | publicado | candidata |
|---|---|---|
| Router − CF, NDCG (seeds con p<0,05) | +0,0411 (5/5) | +0,0420 (5/5) |
| Router − Two-Tower, NDCG | +0,0073 (1/5) | +0,0028 (0/5) |
| Router − Two-Tower, recall | positivo | −0,0038 (0/5) |
| Fusión (control) − CF | +0,0059 | +0,0108 |
| Catálogo completo: Router vs Two-Tower | p=0,017 | p=0,105 |
| Catálogo completo: Router vs CF | p=1,3e-05 | p=1,2e-05 |

**Lectura:**

- El `l2` mejora al Two-Tower en libros cálidos, que el router le deja a CF, y
  lo empeora en fríos, que el router le delega. Por eso el router gana poco
  con el cambio y la distancia con el Two-Tower se cierra.
- La ventaja publicada del router sobre el Two-Tower ya era frágil (1/5 seeds).
  Con la candidata, el router empata con el Two-Tower y sigue superando
  claramente a CF.
- La complementariedad por segmento se mantiene: CF sigue mejor en cálido y el
  Two-Tower en frío.

**Content-based:** mejora en todo y no cambia nada más. Sigue último.

---

## TABLA MAESTRA v8 (2026-09-21)

**Decisión de Matt:** se adoptan las dos configuraciones que ganaron 3/3 en
validación en el experimento 20. La regla del protocolo decide en validación;
test solo dimensionó el cambio.

- Two-Tower de ranking: `l2=1e-5`.
- Content-based: `ranking="perfil"`.

Las dos pasan a `CONFIG_FINAL`. La variante `previa` reproduce la v7, que queda
archivada completa en `resultados/historico/v7/`. La comparación se regenera
con `experimentos/21_comparar_candidata.py`.

**Cómo se armó:** la v8 es la v7 con las filas de content-based, Two-Tower y
router reemplazadas por la corrida de la config adoptada (`01 --modelos` y
`22_fusionar_parciales.py`). Es válido porque las otras seis filas salen del
mismo código y la misma config. El Two-Tower de regresión pasó a `l2=0.0`, que
es exactamente lo que corrió.

| Modelo | RMSE | NDCG@10 | Recall@10 | hit frío | hit cálido |
|---|---|---|---|---|---|
| Popularidad | 2.2363 | 0.4581 | 0.3298 | 0 | 0.2310 |
| Content-based | 2.2388 | **0.2017** | **0.1583** | 0.0720 | 0.1038 |
| Item-kNN | 2.2870 | 0.5533 | 0.4316 | 0.0017 | 0.2896 |
| CF | 2.1950 | 0.5756 | 0.4496 | 0.0017 | 0.3005 |
| NCF reg | 2.2407 | 0.4100 | 0.3001 | 0.0017 | 0.2103 |
| NCF rank | (6.5364) | 0.5203 | 0.4147 | 0.0017 | 0.2760 |
| TT reg | 2.2333 | 0.2903 | 0.2143 | 0.1131 | 0.1183 |
| TT rank | (5.2470) | **0.6149** | **0.5081** | 0.1800 | 0.2678 |
| ROUTER | 2.1950 | **0.6179** | 0.5067 | 0.1382 | 0.2792 |

- **H1 (10 seeds):** +0,0389, con Wilcoxon por usuario significativo en 10/10
  (NDCG y Recall); hit frío 111×.
- **Router:** supera a CF en 5/5 (+0,0420). Frente al Two-Tower da +0,0028 y
  es significativo en 0/5. Catálogo completo: contra el Two-Tower p=0,105,
  contra CF p=1,2e-05.
- Conmutar aporta 3,9× lo que aporta la fusión.
- El orden de los 9 modelos no cambia y el Spearman validación-test es 0,750.

**En curso (cadena en segundo plano):**

- El 11 va primero: re-elige el umbral del router en validación. Si el óptimo
  deja de ser 10, la cadena se frena.
- Después siguen el 04, el 09 (solo las tres filas, luego fusión), el 12, el
  13, el 15 y el 16.
- Artifacts: tablas, H1, H2 y la comparación del router ya están en v8; el
  resto queda marcado como v7 hasta que termine la cadena.

**Tablas en Markdown (2026-09-21).**

- Nuevo `informes/tablas_y_graficos.md`: el contenido del artifact corto, en v8 y editable a mano.
- `16_graficos.py` ahora exporta cada figura también como SVG autocontenido en
  `informes/figuras/`, con colores literales y fondo propio, así se ve igual en
  GitHub.
- Se corrigió la superposición de etiquetas en dos gráficos. En la curva de
  cruce, CF y router terminan casi en el mismo valor. En la dispersión, los
  modelos colaborativos tienen hit frío ≈0 y sus puntos caen juntos.
- Las celdas "…" y las figuras se completan cuando termine la cadena v8.

### Cadena v8 completa (2026-09-21, 12:57–17:48, todos los pasos sin errores)

**Umbral del router (11, validación):** el 10 se sostiene. El mejor es el 30,
con +0,0025, dentro del ruido (en la v7 era +0,0021). El umbral 0 (mandar al
Two-Tower solo los libros sin interacciones) captura el **78%** de la ganancia
máxima del router sobre CF (en la v7, 89%): con el Two-Tower mejorado en
libros tibios, conviene cederle algo más que los fríos.

**Calibración (04):** el RMSE del Two-Tower pasa de 5,21 a **2,31** con
recalibración afín, sin mover el ranking. Sigue siendo ~96% escala.

**Curva de cruce (15) — cambió el punto de cruce:**

| hit@10 | 0 | 1 | 2 | 3-5 | 6-20 | 21-100 | 101+ |
|---|---|---|---|---|---|---|---|
| CF | 0,0015 | 0,0039 | 0,0080 | 0,0241 | 0,1403 | **0,4308** | **0,6767** |
| Two-Tower v7 | 0,2000 | 0,0085 | 0,0265 | 0,0458 | 0,1399 | 0,3324 | 0,5904 |
| Two-Tower v8 | 0,1793 | 0,0149 | 0,0373 | 0,0524 | **0,1537** | 0,3398 | 0,5925 |

El Two-Tower v8 pierde en frío puro, pero mejora en todos los segmentos tibios.
Las curvas ahora se cruzan **entre 6-20 y 21-100** (antes, entre 3-5 y 6-20).

**Intervalos por bootstrap (13):**

| Diferencia | v7 | v8 |
|---|---|---|
| TT − CF, NDCG | +0,0229 [0,0091; 0,0368] | **+0,0320 [0,0184; 0,0459]** |
| Router − CF, NDCG | +0,0372 | +0,0392 [0,0310; 0,0477] |
| Router − TT, NDCG | +0,0142 [0,0048; 0,0236] | +0,0072 **[−0,0021; 0,0166], cruza el cero** |
| Router − TT, recall | +0,0059 (cruzaba el cero) | −0,0008 (cruza el cero) |

**Lectores según su historial (13):** para los que no tienen historial nada
cambia (Popularidad 0,6899, los personalizados 0,1602). Con 1 a 5
interacciones, **el mejor pasa a ser el Two-Tower** (0,5290, contra 0,5107 del
router y 0,4698 de CF). Desde 6 interacciones lidera el router.

**Robustez temporal (12, ventana 2024, 3 seeds):**

- El Two-Tower le gana a CF en 3/3 (en la v7, 2/3).
- El router le gana a CF en 3/3.
- **El router le gana al Two-Tower en 1/3** (en la v7, 3/3).
- Los patrones de segmento se mantienen: CF gana en cálido y el Two-Tower en
  frío.

**Síntesis v8:** todo lo que involucra al Two-Tower contra CF se fortaleció:
H1 10/10, intervalo más alejado del cero, robustez 3/3. La ventaja del router
sobre el Two-Tower desapareció en las cuatro mediciones (sampleado 0/5,
catálogo completo p=0,105, intervalo que cruza el cero, robustez 1/3). El
router sigue superando claramente a CF.

**Pendiente:**

- Actualizar los artifacts: la narrativa del router, los intervalos, la
  robustez, el umbral, el catálogo completo y las figuras.
- En el `.md` (que Matt está editando), cambiar la leyenda de la curva de cruce
  y la nota de versión.

---

## Modelos nuevos y compilación de pruebas (2026-09-21, pedido del director)

El director pidió sumar modelos y mostrar todas las pruebas del Two-Tower.

**Siete modelos nuevos**, bajo la interfaz común y el mismo protocolo:

| Modelo | Familia | Por qué |
|---|---|---|
| Aleatorio | sin personalizar | el piso de referencia |
| User-kNN | vecindad | el espejo de item-kNN: lectores parecidos en vez de libros parecidos |
| BaselineOnly (`surprise`) | nota | solo sesgos: cuánto del RMSE se explica sin personalizar |
| PMF (`surprise`) | nota | factorización probabilística (SVD sin sesgos) |
| NMF (`surprise`) | nota | factorización con factores no negativos |
| BPR-MF (`implicit`) | ranking | la misma pérdida que el Two-Tower, pero solo con IDs: aísla el aporte del contenido |
| EASE (Steck, 2019) | ranking | lineal item-item con solución cerrada, de las baselines más fuertes para top-N |

También quedó implementado **SVD++** (opcional: lento en `surprise`).

**EASE en esta máquina.** Hay que invertir una matriz densa de 46 mil × 46 mil
(8,5 GB en float32). Entra con 32 GB de RAM si se hace así:

- Armar X^T X por bloques, directo sobre una matriz preasignada en orden
  Fortran.
- Invertir en el lugar con Cholesky de LAPACK (`spotrf` + `spotri`).
- Una guarda verifica que LAPACK no copió la matriz; si copiara, la memoria se
  duplicaría.
- B no se materializa: como P es simétrica, el score sale directo de P.
- Medido: ~3,5 min para invertir.

**Verificación contra su referencia**, en datos de juguete:

- EASE contra la fórmula cerrada en numpy: error 2e-7.
- User-kNN contra la suma a mano: error 2e-6.
- El ranking vectorizado de los modelos de `surprise` coincide exactamente con
  su `estimate()`.

Todo queda fijado en 13 tests nuevos (44 en total).

**Tuning:** en curso, en validación (03), con el mismo barrido coordenada a
coordenada. RMSE para PMF y NMF; NDCG@10 para User-kNN, BPR-MF y EASE.

**Todas las pruebas del Two-Tower:** `informes/pruebas_two_tower.md`, generado
por `experimentos/23_compilar_pruebas_two_tower.py` a partir de los CSV. Nueve
familias:

1. Arquitectura
2. Contenido y críticas
3. Atributos
4. Torre del lector
5. Hiperparámetros
6. Objetivo
7. Calibración
8. Umbral del router
9. Mezcla lineal

Cada tabla declara su base y su decisión. Solo entran pruebas medidas con el
protocolo final. Las corridas inválidas (los no-ops de `l2` y `learning_rate`)
quedan afuera y se reportan sus mediciones válidas del experimento 20.

**Tuning de los modelos nuevos, ronda 1** (validación, 1 seed, coordenada a
coordenada desde valores habituales de la literatura; CSV en
`tuning_<modelo>_ronda1.csv`):

| Modelo | Partida | Mejor | Nota |
|---|---|---|---|
| User-kNN | 0,3886 | shrink 1000: **0,3908** | en el borde de la grilla |
| EASE | 0,3927 | λ = 2500: **0,3983** | interior (1000 y 5000 dan menos); con la nota como valor, 0,3546 |
| BPR-MF | 0,3501 | tasa 0,005: **0,3530** | más iteraciones empeoraban con la tasa de partida |
| PMF (RMSE) | 2,1005 | 40 épocas: **1,9637**; reg 0,2: 2,0949 | los dos en el borde |
| NMF (RMSE) | 2,1412 | 30 factores 1,9226, sesgos 1,9324, reg 0,2 ~1,955, 100 épocas 1,9708 | varios ejes a la vez |

Para modelos nuevos no hay config publicada que defender: se toma el mejor
valor de cada eje, sin el umbral de ruido que se exige para cambiar una config
adoptada. Pero un óptimo en el borde de la grilla obliga a extenderla, y varios
ejes que mejoran a la vez obligan a verificar la combinación: ronda 2 para
User-kNN, PMF, NMF y BPR-MF. EASE queda en λ = 2500.

**Rondas 2 y 3 del tuning de los modelos nuevos (validación):**

- **User-kNN:** k = 300, shrink = 1000. k = 1000 (−0,0050) y shrink = 3000
  (−0,0019) dan menos, así que queda en el interior.
- **BPR-MF:** 64 factores, tasa 0,005, reg 0,01, 100 iteraciones. El resto de
  las variantes da ±0,001 o peor. Queda muy por debajo de ALS (0,3530 contra
  0,4019).
- **PMF:** converge con 100 épocas (150 y 250: +0,0005, ruido). Final: 20
  factores, 100 épocas, reg 0,3 (RMSE 1,8907).
- **SVD de CF** (épocas y tasa nunca barridas): **la config se sostiene**.
  40 épocas −0,0055, 100 épocas −0,0286, tasa 0,01 −0,0114, reg 0,2 −0,0047.
  Por eso **BaselineOnly (solo sesgos) le gana en RMSE de forma genuina**
  (validación 1,7989 contra 1,8089; test 2,1791 contra 2,1950): con esta
  sparsity (el libro típico tiene 2 puntuaciones), unos sesgos fuertemente
  regularizados predicen la nota mejor que los factores latentes. CF y router no
  se re-corren.

**Primeros resultados en test (5 seeds):**

| Modelo | NDCG@10 | Recall@10 | Hit cálido | NDCG@10 validación |
|---|---|---|---|---|
| Aleatorio | 0,1191 | 0,0879 | 0,0625 | 0,1096 |
| BaselineOnly | 0,3958 | 0,2982 | 0,2046 | 0,2931 |
| User-kNN | 0,5504 | 0,4301 | 0,2898 | 0,3903 |
| BPR-MF | 0,4978 | 0,3729 | 0,2653 | 0,3527 |
| **EASE** | **0,5752** | 0,4479 | **0,3017** | 0,3982 |

EASE empata con CF (0,5756) y tiene el mejor hit cálido de todos. Es la
baseline más fuerte de la literatura, y el Two-Tower la supera por +0,040.

**PMF y NMF rankean casi como el azar (test NDCG 0,1285 y 0,1174; aleatorio
0,1191). No es un bug.** Rankear por nota predicha falla en top-N: en PMF, sin
sesgos, los libros con UNA puntuación reciben notas extremas (de −4,4 a 11,6), y
los 100 libros con mayor nota predicha tienen mediana de 1 puntuación. El
ranking lo dominan libros casi desconocidos (Cremonesi, Koren y Turrin, 2010).
Es el ejemplo más limpio de la tesis de que predecir bien la nota no alcanza
para recomendar.

**NMF: la config con sesgos era inestable entre semillas.** RMSE en validación
por semilla: 1,8164 / **2,2581** / 1,8163, porque una diverge. Se había elegido
con una sola semilla. Sin sesgos: 1,8817 / 1,8811 / 1,8818 (±0,0003), mejor en
promedio y el NMF canónico. Se adopta sin sesgos y se re-corren sus filas.
El resto de los modelos nuevos da lo mismo con 3 semillas que en el tuning
(PMF 1,8907, BPR-MF 0,3527 contra 0,3530).

## Cierre de los 16 modelos (2026-09-22)

### Hallazgo 1 — el Aleatorio no era aleatorio en catálogo completo

`rank_topk` devolvía los candidatos en el orden en que llegaban. En el
protocolo muestreado no importa, porque el evaluador los baraja. Pero el de
catálogo completo los pasa en el orden del universo, que viene del scraping y
está correlacionado con la popularidad. El "azar" recomendaba a todos los
mismos diez primeros libros del catálogo:

| Aleatorio, catálogo completo | Recall@10 | Cobertura |
|---|---|---|
| antes | 0,0025 (12 veces el azar esperado) | 0,05% (24 libros) |
| después | 0,00002 (4 aciertos en total; se esperaban 3,7) | 16,4% |

**Arreglo:** baraja con su propio RNG, derivado de (semilla, lector) e
independiente del barajado del evaluador. Queda fijado en un test nuevo,
`test_aleatorio_no_depende_del_orden_de_entrada` (45 tests, todos pasan). En el
protocolo muestreado casi no cambia: test 0,1191 → 0,1184, validación 0,1096 →
0,1136, dentro del ruido. Re-corridos: 01 (test y validación), 09, fusión y 16.

**Consecuencia para "veces sobre el azar".** La unidad pasa a ser el recall
esperado exacto de un orden aleatorio. Cada relevante cae en el top-10 con
probabilidad 10/N_u, así que E[recall] es la media de 10/N_u: **0,000205**
(N_u son los candidatos del lector, con mediana 48.779). El Aleatorio medido
queda como control, porque con ~3,7 aciertos esperados entre los 878 lectores es
demasiado ruidoso para usarlo de unidad. Además su recall es bajo aunque acertó
lo esperado: los 4 aciertos cayeron en lectores con muchos relevantes, donde
cada acierto pesa poco.

### Hallazgo 2 — el costo contaba 0 parámetros para cinco modelos

`contar_parametros` (experimento 14) solo conocía los atributos de los modelos
viejos, así que BaselineOnly, PMF, NMF, BPR-MF y EASE daban 0. Se agregaron:

- la matriz `P` de EASE;
- los factores de `implicit` (BPR-MF);
- los de `surprise` (`pu`, `qi`, `bu`, `bi`, `yj`).

Además, los NDCG de "la pregunta de despliegue" estaban copiados a mano de una
corrida vieja (TT 0,6080). Ahora se leen de la tabla maestra, y el script
escribe en `dir_resultados()` como el resto.

### Hallazgo 3 — la inferencia de CF está inflada por la implementación

CF (ALS) puntúa los candidatos de a uno, en un loop de Python con un producto
punto por libro: 73,8 ms sobre el catálogo completo. El Two-Tower hace un solo
producto matriz-vector: 29,8 ms. La diferencia **no es de arquitectura**: ALS
admite la misma precomputación de vectores de ítem.

Los artifacts atribuían la ventaja del Two-Tower sobre CF a la arquitectura, y
estaba mal. La comparación arquitectónica correcta es contra Neural CF, cuyo MLP
se corre por candidato (94,0 ms). No se vectoriza CF porque cambiaría, aunque
sea en empates de punto flotante, filas ya publicadas. La tabla de costo ya
aclara que las implementaciones no están optimizadas.

### Tabla final: 16 modelos

Test con 5 seeds y validación con 3; catálogo completo con seed 42. RMSE entre
paréntesis: modelos de ranking sin calibrar. "—": no predicen la nota.

| Modelo | RMSE | NDCG@10 | Recall@10 | Hit frío | Hit cálido | Puesto test | Puesto validación | NDCG catálogo completo | Puesto catálogo |
|---|---|---|---|---|---|---|---|---|---|
| Router | 2,1950 | 0,6179 | 0,5067 | 0,1382 | 0,2792 | 1 | 2 | 0,0295 | 2 |
| Two-Tower (ranking) | (5,2470) | 0,6149 | 0,5081 | 0,1800 | 0,2678 | 2 | 3 | 0,0251 | 6 |
| CF clásico | 2,1950 | 0,5756 | 0,4496 | 0,0017 | 0,3005 | 3 | 4 | 0,0260 | 5 |
| EASE | — | 0,5752 | 0,4479 | 0,0017 | 0,3017 | 4 | 5 | 0,0290 | 3 |
| Item-kNN | 2,2870 | 0,5533 | 0,4316 | 0,0017 | 0,2896 | 5 | 7 | 0,0260 | 4 |
| User-kNN | 2,3568 | 0,5504 | 0,4301 | 0,0017 | 0,2898 | 6 | 6 | 0,0244 | 7 |
| Neural CF (ranking) | (6,5364) | 0,5203 | 0,4147 | 0,0017 | 0,2760 | 7 | 8 | 0,0187 | 9 |
| BPR-MF | — | 0,4978 | 0,3729 | 0,0017 | 0,2653 | 8 | 9 | 0,0306 | 1 |
| Popularidad | 2,2363 | 0,4581 | 0,3298 | 0,0000 | 0,2310 | 9 | 1 | 0,0197 | 8 |
| Neural CF (regresión) | 2,2407 | 0,4100 | 0,3001 | 0,0017 | 0,2103 | 10 | 10 | 0,0093 | 11 |
| BaselineOnly | **2,1791** | 0,3958 | 0,2982 | 0,0017 | 0,2046 | 11 | 11 | 0,0090 | 12 |
| Two-Tower (regresión) | 2,2333 | 0,2903 | 0,2143 | 0,1131 | 0,1183 | 12 | 12 | 0,0121 | 10 |
| Content-based | 2,2388 | 0,2017 | 0,1583 | 0,0720 | 0,1038 | 13 | 13 | 0,0015 | 13 |
| PMF | 2,2957 | 0,1285 | 0,1222 | 0,0017 | 0,0847 | 14 | 14 | 0,0001 | 15 |
| Aleatorio | 2,3226 | 0,1184 | 0,0878 | 0,0582 | 0,0643 | 15 | 15 | 0,0002 | 14 |
| NMF | 2,2987 | 0,0975 | 0,0908 | 0,0017 | 0,0669 | 16 | 16 | 0,0000 | 16 |

### Catálogo completo: BPR-MF primero

- **BPR-MF pasa del 8.º puesto al 1.º**: el mayor salto entre protocolos, y el
  ejemplo más marcado de la inconsistencia que reportan Krichene y Rendle
  (2020).
  - Es una sola semilla y no hay test pareado contra el router (0,0306 contra
    0,0295), así que no se puede afirmar que lo supere.
  - Si hace falta, se suman BPR-MF y EASE al test pareado de catálogo completo
    (experimento 10).
- **El Two-Tower queda 6.º.** Cuatro baselines lo superan en promedio (BPR-MF,
  EASE, item-kNN y CF), pero contra CF la diferencia no es significativa
  (p = 0,731).
- **El router es el único que está entre los dos primeros en los dos
  protocolos.**
- **PMF y NMF quedan por debajo del azar** (NDCG 0,0001 y 0,0000 contra 0,0002
  del Aleatorio). Su top-10 son libros raros con notas predichas extremas, que
  nadie lee.
- **Veces sobre el azar** (recall / 0,000205):

  | Modelo | Veces |
  |---|---|
  | BPR-MF | 123 |
  | Router | 112 |
  | EASE | 106 |
  | CF | 99 |
  | Item-kNN | 96 |
  | Two-Tower | 90 |
  | User-kNN | 88 |
  | Popularidad | 79 |
  | Content-based | 6 |

### Costo (16 modelos, experimento 14 corrido solo)

| Modelo | Entrenamiento | Inferencia | vs CF | Parámetros | v7 (inferencia) |
|---|---|---|---|---|---|
| Aleatorio | 0,0 s | 2,6 ms | 0,04× | — | — |
| Popularidad | 0,1 s | 27,4 ms | 0,37× | 92.098 | 27,8 ms |
| Item-kNN | 23,8 s | 100,6 ms | 1,36× | 42.810.665 | 99,2 ms |
| User-kNN | 2,5 s | 10,6 ms | 0,14× | 3.072.014 | — |
| BaselineOnly | 1,2 s | 24,7 ms | 0,33× | 56.719 | — |
| PMF | 7,8 s | 27,0 ms | 0,37× | 1.191.099 | — |
| NMF | 24,7 s | 27,1 ms | 0,37× | 1.758.289 | — |
| CF clásico | 2,6 s | 73,8 ms | 1,00× | 1.758.289 | 73,1 ms |
| BPR-MF | 1,9 s | 15,9 ms | 0,22× | 3.686.735 | — |
| EASE | 207,0 s | 148,4 ms | 2,01× | 2.120.510.401 | — |
| Neural CF (regresión) | 21,7 s | 97,3 ms | 1,32× | 2.729.313 | 97,0 ms |
| Neural CF (ranking) | 25,8 s | 94,0 ms | 1,27× | 2.729.313 | 95,8 ms |
| Content-based | 1,1 s | 49,8 ms | 0,68× | 914.580 | 106,5 ms |
| Two-Tower (regresión) | 43,8 s | 30,2 ms | 0,41× | 12.802.304 | 33,2 ms |
| Two-Tower (ranking) | 286,7 s | 29,8 ms | 0,40× | 12.802.304 | 34,3 ms |
| Router | 288,6 s | 161,1 ms | 2,18× | 14.560.593 | 167,9 ms |

- **El router sigue siendo el más lento** (161 ms, porque consulta dos modelos).
  Le sigue EASE (148 ms): para puntuar tiene que leer filas de su matriz de
  8,5 GB.
- **EASE es por lejos el más pesado**: 46.049² = 2.121 millones de valores,
  1.206 veces CF. Crece con el cuadrado del catálogo, así que con un millón de
  libros ocuparía 4 TB. Item-kNN le sigue con 42,8 millones.
- **Los más rápidos entre los personalizados** son User-kNN (10,6 ms) y BPR-MF
  (15,9 ms).
- **Content-based bajó de 106,5 a 49,8 ms**: el ranking por perfil de la v8 es
  un solo producto matriz-vector.
- **Coincidencia de parámetros entre NMF y CF** (1.758.289 los dos). Hay 56.719
  lectores + libros en train (10.670 + 46.049). NMF guarda 30 factores más los
  sesgos (31 por fila); CF guarda ALS de 10 factores más SVD de 20 con sesgos
  (10 + 21).
- **Los modelos que no cambiaron reproducen los tiempos de v7** dentro del
  ruido de medir 50 usuarios. La diferencia más grande es la del Two-Tower (13%
  más rápido), que no puede ser real: su inferencia no cambió.

### Textos corregidos en los artifacts (corto v7, largo v10)

- **"El router encabeza ambos protocolos"**: con 16 modelos es falso. En
  catálogo completo lo supera BPR-MF.
- **Content-based, "novedad y diversidad más altas"**: venía de la v7. Con el
  ranking por perfil (v8) tiene la novedad más alta entre los modelos, pero **la
  diversidad más baja** (0,331). Al ordenar por parecido con el perfil del
  lector, sus diez libros se parecen entre sí, en el mismo espacio de embeddings
  con el que se mide la diversidad. El Aleatorio, que ahora figura como fila de
  referencia, tiene todavía más novedad (17,47 contra 17,33) y cubre el 16,4% del
  catálogo.
- **H3**:
  - "El Two-Tower lo triplica" pasa a 2,5 veces (hit frío 0,1800 contra
    0,0720).
  - El content-based en frío queda apenas sobre el azar (0,0720 contra 0,0582).
  - En catálogo completo rinde 6 veces el azar, no "una vez".
- **H1**: con negativos muestreados supera a las 13 baselines (a EASE por
  +0,0397). Con catálogo completo, cuatro baselines lo superan en promedio.
- **Two-Tower en catálogo completo, dos números**: 0,0251 en el experimento 09
  y 0,0248 en el 10, con el mismo seed. Es el no determinismo de torch en CPU,
  documentado en `two_tower.fit` (~0,003 entre fits idénticos). Se sacaron los
  números del párrafo del test pareado y queda solo el p-valor.
- **Costo**:
  - Tabla de 16 modelos en el artifact corto y de 7 en el largo.
  - La ventaja del Two-Tower en inferencia se explica contra Neural CF (ver
    hallazgo 3).
  - EASE pasa a ser el modelo más pesado.
- **Cantidad de modelos**: todos los "nueve modelos" pasaron a dieciséis o a
  "todos los modelos".
- **Medianas de candidatos**: el "≈ 109" y el "≈ 48.779" de la tabla de
  protocolos son medianas por lector (100 + 9 positivos; 48.868 − 89 leídos).
  Ahora se calculan en lugar de estar escritos a mano.
- **Cita**: la forma correcta es "Ferrari Dacrema et al. (2019)", porque el
  apellido es compuesto. Corregida en `24_compilar_tuning_baselines.py` y en
  `informes/tuning_baselines.md`. En entradas viejas de esta bitácora quedó
  "Dacrema".

## Totales del dataset corregidos (2026-09-23)

**"500.725 interacciones" contaba dos veces el test.** El número sumaba la
tabla principal (482.306 filas) y el test congelado (18.419). Pero 18.310 de
los pares (lector, libro) del test también están en la tabla principal: el
refresh volvió a traer la actividad de 2025-26, que el split excluye de train.

| Magnitud | Valor |
|---|---|
| Puntuaciones únicas (lector, libro), escala 1 a 10, 2008-2026 | **482.415** |
| Lectores registrados / con al menos una puntuación | 11.345 / 10.703 |
| Libros en la tabla / con resumen / con al menos una interacción | 136.404 / 48.943 / 51.114 |
| Universo de evaluación (resumen y al menos una interacción) | 48.868 |
| Críticas de texto / libros con crítica | 105.401 / 25.519 |

**Distribuciones:**

- Rating: media 7,24, mediana 7, moda 8. El 86,9% de las puntuaciones está
  entre 6 y 10 (corregido el 2026-09-24: el 86,8% salía de sumar porcentajes
  redondeados).
- Interacciones por lector: mediana 9, media 45,1, máximo 2.821.
- Interacciones por libro: mediana 2, media 9,4, máximo 2.248.
- El 44,7% de los libros tiene una sola interacción, y el 1% más popular
  concentra el 38,8% de todas.

No cambia ningún resultado: los splits siempre usaron la tabla principal hasta
2024 como train y el test congelado como test. Solo cambia el total descriptivo.

**Corregido en:**

- los dos artifacts (corto v8, largo v11);
- en la portada del largo, además: "Nueve modelos" pasó a "Dieciséis", el
  recuadro "Modelos 9" a 16, y "el único capaz de recomendar un libro nuevo" a
  "el único que recomienda con acierto" (content-based también puntúa libros
  nuevos).

El README ya decía ~482.000.

**Artifact corto (v9): la frase del protocolo común tenía la conclusión
invertida.** Decía que igualar el filtro "va en contra del modelo propuesto".
Lo medido el 2026-09-09 (entrada "PROTOCOLO COMÚN") es lo opuesto: la
asimetría favorecía a los modelos sin contenido, que ganaban hasta 0,006 de
NDCG@10 con interacciones sobre libros que los de contenido no pueden
representar. La igualación les elimina esa ventaja. Corregida.

## Notas para la redacción de la tesis (2026-09-23)

Cosas que ya quedaron comprometidas en secciones entregadas y que otra sección
tiene que cubrir:

- **5.5 (Limitaciones)**: el universo se define con interacciones de todo el
  período, incluidas las de 2025-26.
  - Coincide en un 99,8% con los libros que tienen resumen (48.868 de 48.943).
  - Incluye los libros incorporados después del corte, que forman el segmento
    frío de test.
  - Base: entrada del 2026-09-09, hallazgo 4, y la limitación ya redactada en
    el artifact largo.
- **4.2 (Resultados en validación)**: el 36,5% de los lectores de validación no
  tiene historia, contra el 1,6% en test. Eso explica por qué los valores de
  ambas particiones no se comparan y por qué Popularidad queda primera en
  validación. La 3.4 remite a la 4.2 para esto.
- **4.10 (Robustez temporal)**: la 3.3 anuncia la ventana independiente
  (entrenamiento hasta 2023, test 2024) sin re-tunear.


## Mezcla lineal CF + content-based, repetida con la configuración final (2026-09-23)

La prueba del híbrido ponderado (puntaje = α · CF + (1 − α) · content-based)
estaba medida en el experimento 07 con el content-based que ordenaba por nota
predicha, no con el final (similitud al perfil). `HybridRecommender` tenía el
mismo problema: le pedía a content-based la nota predicha aunque el modelo
estuviera configurado con perfil.

**Cambios:**

- `hybrid.py` suma `cb_ranking`. El valor por defecto conserva el
  comportamiento anterior.
- Con `cb_ranking="perfil"`, el híbrido pide el puntaje de ranking.
- Test nuevo, verificado por mutación. La suite queda en 46 tests.
- Se re-corrió en `experimentos/26_mezcla_lineal.py`: validación, 3 semillas,
  ALS para el lado de CF, como en la versión original.

| α (peso de CF) | NDCG@10 | Hit frío | Hit cálido | (07, versión vieja) |
|---|---|---|---|---|
| 0,0 (solo content-based) | 0,1718 | 0,0804 | 0,0944 | 0,1216 |
| 0,3 | 0,3065 | 0,0115 | 0,1795 | 0,2448 |
| 0,5 | 0,3695 | 0,0114 | 0,2178 | 0,3455 |
| 0,7 | 0,3937 | 0,0114 | 0,2354 | 0,3848 |
| 0,9 | 0,4027 | 0,0114 | 0,2427 | 0,4008 |
| 1,0 (solo CF) | 0,4030 | 0,0114 | 0,2432 | 0,4019 |

**Controles:**

- α = 0 coincide con el content-based solo en validación (0,1725 con 3
  semillas).
- α = 1 coincide con CF solo (0,4041), dentro del ruido.

**Conclusión:**

- No cambia: ninguna mezcla supera a CF, y la mejor (α = 0,9) empata con él.
- Suma un dato: en cuanto α > 0, el hit frío cae al nivel de CF (0,0114).
  - En la mezcla, un libro sin historia recibe el peor puntaje de la parte de
    CF (−1 tras la normalización) y queda al fondo.
  - Es el argumento a favor de conmutar en lugar de promediar.

Queda en la tesis como Tabla 3.6 (sección 3.7) y en el Anexo B
(`informes/pruebas_two_tower.md`, sección 9, regenerado).


## Estadísticas del dataset en un script (2026-09-24)

`experimentos/27_estadisticas_dataset.py` regenera todos los números
descriptivos del Cap. 3 y los escribe en `resultados/estadisticas_dataset.csv`:

- Tabla 3.1 y los números del 3.1;
- tablas 3.2 y 3.3;
- las proporciones de cold-start del 3.4;
- las medianas de candidatos del 3.9.

Hasta ahora estaban calculados a mano en una sesión. Coinciden todos con lo ya
redactado salvo uno: el porcentaje de puntuaciones entre 6 y 10 es 86,9%, no
86,8%. El valor anterior salía de sumar porcentajes ya redondeados, y se
corrigió en el 3.1.

Datos de la máquina, para el 3.11:

- AMD Ryzen 7 5700X3D, 8 núcleos y 16 hilos;
- 32 GB de RAM, sin GPU.

Los artifacts dicen "CPU de 8 hilos". El número correcto son 8 núcleos: torch
usa 8 hilos. Hay que corregirlo cuando se regeneren.

## CF separado en SVD y ALS (2026-09-24, decisión de Matt)

En la tesis, "CF clásico" pasa a ser dos modelos. Eran dos modelos en una sola
fila, y por eso costaba nombrarlo.

- **SVD** (surprise, con sesgos): predice la nota y ordena por nota predicha,
  como PMF y NMF.
  - Es un modelo propio (`svd` en `surprise_models.py` y `CONFIG_FINAL`), con
    los mismos hiperparámetros que el SVD de `cf_classic`.
  - Un test fija que sus predicciones son idénticas a las de CF.
- **ALS** (implicit): es `cf_classic` tal como estaba. Todas sus métricas de
  ranking siguen igual; va en la familia de ranking implícito, sin RMSE.
- El híbrido conmutado pasa a ser ALS + Two-Tower, que es lo que siempre fue.

Suite: 48 tests.

**Resultados de SVD** (re-corridos 01 test y validación, 09 y fusión):

| | Test (5 semillas) | Validación (3) |
|---|---|---|
| RMSE | 2,1950 (= CF) | 1,8099 (= CF) |
| MAE | 1,5206 (= CF) | — |
| NDCG@10 | 0,3695 | 0,2758 |
| Recall@10 | 0,2787 | — |
| MAP@10 / MRR | 0,2778 / 0,5542 | — |
| Hit frío / cálido | 0,0017 / 0,1942 | — |
| NDCG@10 catálogo completo | 0,0062 (cobertura 0,35%) | — |

**Lectura.**

- Ordenando por nota predicha, SVD queda 12.º de 17 en test.
- Supera a PMF (0,1285), que es SVD sin sesgos: el sesgo del libro aporta una
  señal parecida a la popularidad.
- Queda por debajo de BaselineOnly (0,3958), que tiene solo sesgos: sumarle
  factores a los sesgos EMPEORA el ranking aunque la nota se prediga casi
  igual.
- Es otra instancia de "predecir bien la nota no alcanza para recomendar"
  (Cremonesi et al., 2010).

**Pendiente por la separación:**

- Los artifacts siguen con 16 modelos y "CF clásico" / "Router".
- `24_compilar_tuning_baselines.py` todavía rotula "CF clásico: ALS/SVD".
- `16_graficos.py` rotula "CF clásico".
- El costo (14) no tiene fila SVD; su entrenamiento está incluido en el de CF.

## Artifacts, gráficos y anexos pasados a 17 modelos (2026-09-30)

**Costo con ALS y SVD separados.** `cf_classic` suma `entrenar_svd` (default
True). El experimento 14 lo mide con False, así que la fila ALS ya no incluye
el SVD:

| Modelo | Entrenamiento | Inferencia | Parámetros |
|---|---|---|---|
| ALS | 0,6 s | 73,5 ms | 567.190 |
| SVD | 2,3 s | 25,9 ms | 1.191.099 |
| (CF junto, antes) | 2,6 s | 73,8 ms | 1.758.289 |

- EASE queda en 3.739 veces los parámetros de ALS; item-kNN, en 75 veces.
- El híbrido conmutado sigue incluyendo el SVD, que usa para la nota:
  14.560.593 parámetros.
- Tiempos: Two-Tower 288,5 s / 33,2 ms; híbrido 286,9 s / 156,1 ms (sigue
  siendo el más lento); EASE 206,6 s / 150,8 ms.

**Gráficos (16):**

- Rotulados "ALS" e "Híbrido conmutado".
- La dispersión suma SVD (17 puntos).
- El margen derecho de los gráficos de líneas ahora depende de la etiqueta
  más larga; "Híbrido conmutado" quedaba cortado.

**Anexos:**

- 23 (pruebas del Two-Tower): "umbral del híbrido conmutado", "ALS solo",
  mezcla ALS + content-based, calibración contra SVD.
- 24 (tuning): secciones "SVD" (después de NMF) y "ALS" (antes de BPR-MF).

**Artifacts (corto v10, largo v12):**

- 17 modelos: SVD en factorización; ALS en ranking implícito, sin RMSE.
- "catorce baselines".
- Un paso final renombra CF → ALS y router → híbrido conmutado, solo en el
  texto visible. Falla si queda alguno.
- Corrección: los "dieciséis hiperparámetros auditados" del Two-Tower son
  otro dato y NO pasan a diecisiete.
- "CPU de 8 hilos" → "CPU de 8 núcleos".
- Frase vieja corregida: "los cuatro modelos sin contenido devuelven el mismo
  RMSE frío (2,4561)".
  - Con 17 modelos son DIEZ los que coinciden: los que devuelven la media
    global ante un libro desconocido.
  - SVD y BaselineOnly suman el sesgo del lector y quedan en 2,3716 y 2,3415.

## 2026-09-30 — Sección 4.1: verificaciones al redactar

**El 0.0017 de hit frío de los modelos sin contenido no es señal.**

- Los once modelos que usan solo identificadores dan exactamente
  0,0016945 de hit@10 frío, con el mismo desvío. Un valor idéntico en
  modelos distintos tiene que venir del protocolo, no de los modelos.
- Causa: los 14 lectores de test sin interacciones en train (1,6%).
  - Estos modelos no pueden puntuarlos: `rank_topk` devuelve los candidatos
    en su orden de entrada, que el evaluador baraja.
  - Para esos lectores la lista queda al azar, y algún libro frío cae entre
    los diez primeros.
  - Esperado si esos lectores se ordenan al azar: 0,00151. Observado:
    0,00169 ± 0,00045 (5 semillas).
- Se descartó la otra explicación posible: ningún lector tiene menos de 10
  candidatos cálidos.
- Popularidad da 0: ordena a todos los lectores igual, y los libros fríos
  (promedio bayesiano = media global) nunca llegan al top 10.
- Script: scratchpad `frio_lectores.py`.

**PMF: libros con una sola puntuación arriba del ranking.** Re-verificado
con la configuración final (semilla 42):

- El 43,9% de los libros de train tiene una sola puntuación (44,7% en el
  dataset completo, sección 3.1).
- Las predicciones para esos libros van de −6,9 a 15,4. La entrada de
  2026-09-2x decía −4,4 a 11,6: era otra configuración.
- Para el lector mediano, la mediana de puntuaciones en train de su top 100
  es 1.
- El 35,1% de las predicciones del top 100 cae fuera de [1, 10].
- Script: scratchpad `pmf_extremos.py`.

**Fuentes de la Tabla 4.1:**

- NDCG@10, Recall@10 y los hit salen de `tabla_maestra.csv`.
- MAP@10 y MRR salen de `metricas_completas_sampleado.csv`. MAE también
  (Tabla 4.2).
- Entre las dos corridas solo difiere BPR-MF: NDCG 0,4978 contra 0,4980,
  Recall 0,3729 contra 0,3730. El BPR de `implicit` no es determinista con
  varios hilos. El resto coincide exacto.
- Diferencias informadas en el texto:
  - Two-Tower − ALS en Recall@10 = 0,0585 → **0,058** (0,059 salía de
    restar los valores ya redondeados).
  - En NDCG@10 = 0,0393.
- El desvío del NDCG@10 entre semillas va de 0,0008 (content-based) a
  0,0061 (Two-Tower).

**Figura 4.1 (dispersión, experimento 16):**

- Los puntos destacados se dibujan al final. EASE (gris) tapaba el punto
  de ALS.
- Ejes: "libros sin historial" / "libros con historial". Antes decían
  "ítems NUEVOS" / "ítems CON historia".
- Los artifacts todavía tienen la versión anterior. Se actualiza con el
  próximo cambio.

**`tesis/armar_docx.py`:**

- Encabezados de tabla con cursiva: se veían los asteriscos ("*Hit*@10
  frío", Tabla 3.6).
- Grupos de filas: solo se combinaba la primera celda vacía. Ahora el grupo
  entero, centrado verticalmente.
- Ancho de columnas medido en puntos, con mayúsculas más anchas:
  "NDCG@10" y "MAP@10" se cortaban en dos líneas.

## 2026-10-01 — Sección 4.2: validación separada por lector (experimento 28)

**Quiénes son los lectores sin historial:**

- Validación tiene 1.738 lectores. 634 no tienen historial en train_tune
  (36,5%).
- Son los que puntúan por primera vez en 2023-24 (392 + 242).
- Desde 2025 solo aparecen 14 lectores nuevos: los 14 sin historial de
  test.

**Qué reciben de los modelos:**

- Todo modelo personalizado devuelve, ante un lector desconocido, los
  candidatos en su orden de entrada, que el evaluador baraja.
- Por eso esos lectores le aportan a todos el mismo NDCG@10 por semilla:
  0,0850 / 0,0819 / 0,0913 (media 0,0861).
- Excepciones:
  - El content-based los ordena por argsort de un puntaje constante:
    0,0879.
  - Aleatorio: 0,0903.
  - Popularidad: 0,3771.

**El NDCG en lectores con historial sale exacto sin re-entrenar:**

- W = (A − f·R) / (1 − f), con A la media de `tabla_maestra_validation`.
- Verificado evaluando ALS directo: 0,586659 por los dos caminos.

**Resultados con historial:**

- Validación reproduce el orden de test. 15 de 17 modelos quedan en el
  mismo puesto; Item-kNN y User-kNN se cruzan.
- Popularidad pasa del 1.º al 9.º puesto, igual que en test.
- En los 17 modelos, el valor con historial supera al de test por menos de
  0,02. El máximo es el content-based, +0,0193.
- Two-Tower − ALS:

  | Lectores | Diferencia |
  |---|---|
  | todos (validación) | 0,0198 |
  | con historial (validación) | 0,0312 |
  | test | 0,0393 |

  0,0312 × 0,635 = 0,0198: en validación, las diferencias entre modelos
  personalizados son el 63,5% de las que hay entre los lectores con
  historial. El ruido de torch también: la relación señal/ruido se
  conserva.

**Composición, validación contra test:**

| | validación | test |
|---|---|---|
| historial mediano | 16 | 88,5 |
| positivos por lector | 5 | 9 |
| lectores con más de 100 puntuaciones previas | 24,3% | 45,2% |
| interacciones sobre libros sin historial | 23,7% | 23,8% |

**Hit frío de los modelos sin contenido (validación):**

- Observado: 0,0114.
- Esperado solo por los lectores sin historial: 0,0120.

**Supera la entrada del 2026-09-16** ("la composición explica el 89% de
la brecha"):

- Ese cálculo aplicaba a validación el NDCG por segmento de historial
  medido en test.
- El segmento sin historial de test tiene 14 lectores, y para Popularidad
  el cociente daba −390%.
- La separación directa es más limpia. Sin los lectores sin historial,
  validación y test casi coinciden.

**Script y salidas:**

- `experimentos/28_validacion_por_lector.py` (~30 min).
- `resultados/validacion_por_lector.csv` y `validacion_composicion.csv`.

**Otros cambios:**

- `armar_docx.py`: los epígrafes ya no se parten entre páginas. El de la
  Tabla 4.3 dejaba dos líneas al pie.

## 2026-10-07 — Ablación del Two-Tower sobre la configuración final (experimento 29, para la 4.6)

Validación, 3 semillas (42, 1, 2). Cada variante saca un componente de la
configuración FINAL. Las pruebas de la Tabla 3.8, en cambio, eran
secuenciales, cada una contra la configuración vigente en su momento.

| Variante | NDCG@10 | Δ | Semillas por debajo | Wilcoxon p<0,05 | Hit frío | Hit cálido | NDCG con historial | Δ con historial |
|---|---|---|---|---|---|---|---|---|
| final | 0,4239 | — | — | — | 0,1564 | 0,2123 | 0,6179 | — |
| sin contenido (solo ID) | 0,3750 | −0,0488 | 3/3 | 3/3 | 0,0114 | 0,2289 | 0,5410 | −0,0769 |
| sin identificador (resumen + género) | 0,3094 | −0,1145 | 3/3 | 3/3 | 0,1161 | 0,1665 | 0,4377 | −0,1802 |
| sin resumen | 0,4212 | −0,0027 | 3/3 | 1/3 | 0,1574 | 0,2113 | 0,6136 | −0,0043 |
| sin género | 0,4228 | −0,0011 | 3/3 | 0/3 | 0,1527 | 0,2128 | 0,6161 | −0,0017 |
| sin autor | 0,4152 | −0,0086 | 3/3 | 3/3 | 0,1141 | 0,2208 | 0,6043 | −0,0136 |
| sin editorial | 0,4208 | −0,0031 | 3/3 | 1/3 | 0,1498 | 0,2129 | 0,6130 | −0,0049 |
| sin autor ni editorial | 0,4039 | −0,0199 | 3/3 | 3/3 | 0,0952 | 0,2211 | 0,5865 | −0,0314 |
| sin dropout de cold-start | 0,4192 | −0,0047 | 3/3 | 3/3 | 0,1365 | 0,2162 | 0,6104 | −0,0074 |

**Lectura:**

- **Todos los componentes suman en promedio:** las 8 variantes quedan por
  debajo de la final en las 3 semillas.
- **Son significativos** (Wilcoxon por lector, 3/3) el contenido en conjunto,
  el identificador, el autor, autor + editorial y el *dropout* de
  *cold-start*.
- **Quedan dentro del ruido** el resumen, el género y la editorial por
  separado.
- **HALLAZGO: el resumen es redundante con autor y editorial.**
  - Sin el resumen, el NDCG baja 0,0027 (menos que el ruido de 0,003) y el
    acierto en libros nuevos no baja (0,1574 contra 0,1564).
  - La señal de *cold-start* la llevan el autor y la editorial: sin ambos, el
    hit frío cae de 0,156 a 0,095 (−39%); sin el autor solo, a 0,114.
  - El resumen sí aporta cuando faltan los dos categóricos: sin autor ni
    editorial todavía queda 0,095, contra 0,011 sin ningún contenido.
- **Autor y editorial también se solapan** (NMI 0,652): por separado, la
  editorial no es significativa y el autor cuesta la mitad que en la Tabla
  3.8 (−0,0086 contra −0,0169, medido cuando la editorial todavía no estaba).
- **El contenido cuesta acierto en libros con historial:** sin contenido, el
  hit cálido SUBE (0,2289 contra 0,2123). Es el mismo compromiso que hay
  entre el Two-Tower y ALS.
- **El *dropout* de *cold-start*** cambia 13% de acierto en libros nuevos
  (0,1365 → 0,1564) por un poco de acierto cálido (0,2162 → 0,2123); el neto
  es positivo y significativo.
- **"Sin identificador" mezcla dos cosas:** `ContentOnlyItemTower` tampoco
  usa autor ni editorial. La caída (−0,1145) combina sacar el ID con sacar
  los categóricos, y hay que decirlo así en la tesis.
- **Coherente con la Tabla 3.8:** mismas direcciones y magnitudes del mismo
  orden (solo ID −0,0539 → −0,0488; solo contenido −0,1086 → −0,1145).

**Pendiente posible:** ver si el resumen ayuda en los libros nuevos de autor
desconocido (34% de las filas frías). Hace falta re-correr la final y "sin
resumen" guardando los aciertos por ítem (~40 min).

**Script y salidas:**

- `experimentos/29_ablacion_two_tower.py`; `--resumen` arma la tabla.
- `resultados/ablacion_two_tower.csv`, `_por_lector.npz` y `_resumen.csv`.

---

## 2026-10-14 — Capítulo 4 completo (4.4 a 4.11): experimentos 30, 31 y 33

Las secciones 4.4 a 4.11 quedaron escritas en `tesis/borrador.md` y en el
Google Doc, con las Tablas 4.5 a 4.16 y la Figura 4.2. Las tablas salen de
`experimentos/32_tablas_capitulo_4.py` (→ `informes/tablas_capitulo_4.md`),
que también imprime los números que cita el texto. Para escribir hicieron
falta tres análisis nuevos.

**Experimento 30: qué libros hay en cada segmento de historial y qué
críticas tienen** (`experimentos/30_perfil_segmentos_y_criticas.py` →
`perfil_segmentos.csv` y `cobertura_criticas.csv`).

- **Los libros sin historial de test son novedades editoriales:**
  - año de edición mediano 2025, contra 2017–2018 en los libros con 1 a 20
    interacciones; el 65,5% de sus interacciones es de libros editados desde
    2024;
  - el 65,6% de esas interacciones tiene un autor conocido y el 96,3%, una
    editorial conocida;
  - reúnen 1,69 interacciones de test por libro, contra 1,24 en los libros
    con una sola interacción.
  - Esto explica por qué el Two-Tower acierta más en libros sin historial
    (0.179) que en los de 1 a 5 interacciones: esos últimos son la cola larga
    vieja.
- **Ningún libro sin historial tiene críticas utilizables** (por
  construcción). La disponibilidad crece con el historial: 31% de las
  interacciones de test en libros con una interacción y más del 99% desde 21.
  En total, el 47,8% de los libros del universo tiene críticas, y concentran
  el 64,5% de las interacciones de test.
- El 96,4% de los lectores de entrenamiento escribió al menos una crítica
  utilizable.

**Experimento 31: los cinco mejores en catálogo completo, de a pares**
(`experimentos/31_catalogo_completo_pareado.py` →
`catalogo_completo_pareado.csv`, `catalogo_completo_por_modelo.csv` y
`catalogo_completo_por_lector.npz`; semilla 42, Wilcoxon por lector).

- **BPR-MF, el híbrido y EASE no se distinguen** entre sí (p > 0,5 en los
  tres pares).
- **El híbrido supera a ALS** (p = 0,0005) **y al Two-Tower** (p = 0,046).
  Con negativos muestreados no superaba al Two-Tower.
- **ALS y el Two-Tower empatan** (p = 0,49). BPR-MF supera al Two-Tower
  (p = 0,034), pero no a ALS (p = 0,13).
- **Por qué cae el Two-Tower:**
  - su hit frío pasa de 0.18 (negativos muestreados) a 0.012, porque cada
    libro nuevo compite con todo el catálogo;
  - su hit cálido es el más bajo de los cinco (0.0117, contra 0.0145 de ALS);
  - pone un 4,1% de libros sin historial en sus listas.
- **Por qué gana el híbrido:** conserva casi todo el acierto cálido de ALS
  (0.0140) y la mayor parte del frío del Two-Tower (0.0092). Es el único que
  combina los dos segmentos en este protocolo.
- **BPR-MF sube por el acierto cálido** (0.0175, el más alto); su hit frío es
  0.

**Experimento 33: mecanismo del autor** (`experimentos/33_autor_por_segmento.py`
→ `autor_por_segmento.csv`; validación, 3 semillas, final contra sin autor).

| Libros (validación) | Interacciones | Final | Sin autor | Diferencia |
|---|---|---|---|---|
| Sin historial, autor conocido | 15,1% | 0.2151 | 0.1256 | −0.0896 |
| Sin historial, autor desconocido | 8,6% | 0.0527 | 0.1028 | +0.0501 |
| Con historial | 76,3% | 0.2123 | 0.2199 | +0.0077 |

- Confirma con la configuración final lo que se había visto el 2026-09-14:
  - toda la pérdida está en los libros nuevos de autor conocido (−42%);
  - en los de autor desconocido el atributo resta, y sin él el acierto se
    duplica.
- El saldo es positivo porque los de autor conocido son mayoría (64%).

**Google Doc:**

- Inserción con `tesis/gdoc_insertar.py`, en fases y releyendo antes de cada
  lote:
  - texto (2 lotes);
  - estilos (1);
  - tablas (4);
  - formato (4).
- Verificado:
  - los 80 bloques y las 12 tablas son idénticos al borrador;
  - la exportación a PDF muestra las tablas con el estilo académico de las
    anteriores.
- La figura 4.2 queda como "[Imagen: figura_4_2_cruce.png]", para insertarla
  a mano.

## 2026-10-27 — Variación del Two-Tower con la misma semilla: generador global de Keras, no los hilos

Surgió al revisar seis diferencias entre tablas que marcó otro chat (4.1 contra
4.11, 3.5 contra 4.3, 3.6 contra 3.5, 4.12 contra 4.13, 4.9 contra 4.10 y el
tiempo de la 4.16). Ninguna es un error de copia.

**Mecanismo:**

- `ColdStartDropout` (`src/models/two_tower.py:249`) arma su máscara con
  `keras.random.uniform` sin semilla, así que usa el `SeedGenerator` global de
  Keras.
- `keras.utils.set_random_seed` (Keras 3.11.2) reinicia `random`, numpy y
  torch, pero no ese generador. Se crea una vez por proceso y su estado avanza
  con cada lote de entrenamiento.
- Por eso, con la misma semilla, el resultado del Two-Tower depende de los
  Two-Tower que se entrenaron antes en el mismo proceso. Es la única llamada
  aleatoria sin semilla en `src/`.

**Prueba:** "sin autor", semilla 42, validación, tres entrenamientos en un mismo
proceso nuevo.

| Entrenamiento | NDCG@10 | Hit frío | Hit cálido |
|---|---|---|---|
| A: primero del proceso | 0.418278 | 0.110487 | 0.221708 |
| C: segundo, sin reiniciar el generador | 0.421571 | 0.115142 | 0.220645 |
| B: tercero, reiniciando el generador | 0.418278 | 0.110487 | 0.221708 |

- B es idéntico a A en todos los decimales, y A repite exactamente una corrida
  anterior hecha en otro proceso. El entrenamiento en CPU con 8 hilos es
  determinista.
- A − C = 0.0033 de NDCG. Es el ruido de ~0.003 que usa la sección 3.8.

**Qué explica:**

- **4.9 contra 4.10:** "sin autor" quedó en una posición distinta en los
  experimentos 29 y 33. La configuración final se entrenó primero en los dos y
  salió idéntica en las tres semillas.
- **4.12 contra 4.13:** en el 31, el Two-Tower es el primero que usa el
  generador; en el 9 y en el 10 se entrena después de otros Two-Tower.
- **4.1 contra 4.11 y 3.5 contra 4.3:** el Two-Tower propio del híbrido se
  entrena en otra posición. ALS es determinista, así que la diferencia sale
  toda de ahí.

**BPR-MF sí varía por los hilos:**

- `implicit` actualiza los factores en paralelo. Dos fits con semilla 42 dan
  factores distintos (máx. |dif| = 0.022); con `num_threads=1` salen idénticos.
- Por eso BPR-MF cambia entre la 4.12 y la 4.13 (NDCG 0.0306 contra 0.0304).
  ALS y EASE coinciden exactos.
- Neural CF no tiene llamadas aleatorias sin semilla. Por código es
  determinista; no se midió.

**Otra diferencia, que nadie marcó:** α = 0,0 en la 3.6 (0.1718) contra el
*content-based* de la 4.3 (0.1725). Con lectores sin historial, el híbrido
devuelve los candidatos sin reordenar (`hybrid.py`) y el *content-based*
ordena un empate. El evaluador baraja los candidatos, así que los dos órdenes
son al azar, pero distintos.

**Qué queda:**

- El comentario de `fit` en `two_tower.py` ("ALCANCE de esta semilla")
  atribuye la variación a los hilos y es incorrecto.
- No se cambia el comportamiento. Reiniciar el generador al comienzo de `fit`
  haría reproducible cada entrenamiento, pero cambiaría todos los números del
  Two-Tower ya reportados.
- Texto de la tesis para corregir (lo aplica Matt): 3.10 y 5.5 atribuyen la
  variación de los modelos neuronales a los hilos. Eso vale para BPR-MF,
  no para el Two-Tower.

---

## 2026-10-29 — Cap. 6 y Anexos A y B escritos e insertados en el Doc

Matt pidió el Cap. 6 y los anexos, con sentido respecto de lo ya escrito y en
sus palabras. Antes de escribir se leyeron sus 134 párrafos editados en el Doc
(sugerencias): reemplaza "constituye/resulta" por "es/son", "En consecuencia"
por "Por lo tanto", "De este modo" por "Así", "por su parte" por "Por otro
lado/En cambio", y saca "Se puede observar que". El texto nuevo sigue ese
registro.

**Qué se entregó:**

- Cap. 6: 6.1 Conclusiones (objetivo, datos y protocolo, hipótesis con sus dos
  matices, críticas, complementariedad e híbrido, protocolo y *rating* frente a
  *ranking*, más allá de la precisión y costo, cierre) y 6.2 Trabajo futuro
  (*cold-start* de lector, autores desconocidos, críticas solo en el
  entrenamiento, codificador de texto y año de edición, criterio del híbrido,
  generalización y evaluación en línea).
- Anexo A: Tabla A.1 (configuración final de los 17 modelos, leída de
  `config_final.py` y de los valores por defecto de cada clase), A.2 y A.3
  (todas las rondas del ajuste de los modelos de referencia).
- Anexo B: Tablas B.1 a B.6 (torres, contenido textual, atributos,
  entrenamiento, regresión y calibración). Cada grupo muestra su configuración
  vigente, como la Tabla 4.7.
- Todas las tablas salen de `experimentos/34_tablas_anexos.py` →
  `informes/tablas_anexos.md`.
- Verificado en el Doc: los párrafos del Cap. 6 y de los anexos son idénticos
  al borrador, y las celdas de las nueve tablas coinciden.

**Hallazgos al armar los anexos:**

1. **Criterio de adopción en los modelos de referencia.** User-kNN
   (*shrink* 1.000, +0.0023) y BPR-MF (tasa 0,005, +0.0028) adoptaron mejoras
   menores al ruido de 0.003; Item-kNN (k = 4.000, +0.0013) y ALS (α = 3 con
   20 factores, +0.0015) no. El corte de hecho fue ~0.002. El Anexo A lo
   describe tal cual y aclara que son diferencias muy menores que la ventaja
   del Two-Tower sobre ALS. La oración de la 3.8 "En item-kNN, ALS y Neural CF
   ... ninguna de las variaciones exploradas supera a la configuración
   inicial" no es exacta para Item-kNN y ALS (las superan por menos de 0.002).
2. **Torre del libro (experimento 07).** `pruebas_two_tower.md` atribuye al
   `cs_drop` que la torre combinada tenga más acierto en frío que la de solo
   contenido. No es así: la de solo contenido tampoco tiene autor ni
   editorial, y la ablación de la 4.6 muestra que sin ellos el acierto en frío
   con identificador (0.0952) queda por debajo del de solo resumen y género
   (0.1161). El Anexo B lo atribuye al autor y la editorial.
3. **"Los únicos modelos" en catálogo completo.** La 4.8 y la 5.1 dicen que el
   Two-Tower y el híbrido son los únicos que recomiendan libros nuevos en
   catálogo completo; solo se midió en los cinco modelos de la Tabla 4.13.
4. **Calibración.** El Two-Tower calibrado (RMSE 2.3066, semilla 42) queda
   apenas por debajo del modelo aleatorio en test (2.3226, Tabla 4.2).

**Cambios en `tesis/gdoc_insertar.py`:** `--al-final` (los anexos van después
de "Apéndices o Anexos"), números de tabla con letra (Tabla A.1) y, en la fase
`estilos`, los marcadores de tabla se pasan a cuerpo: al insertar después de
un título heredaban su salto de página, y la tabla con su epígrafe habría
empezado en página nueva.


---

## 2026-11-06 — Sensibilidad a la definición de relevancia (experimento 35)

**Por qué:** el Two-Tower se entrena con toda puntuación como positivo (3.6), así
que un 1 cuenta igual que un 10. La pregunta esperable del jurado (la marcó
también una revisión externa) es si acierta los libros que le van a gustar al
lector y no solo los que va a leer.

**Qué se hizo:** `experimentos/35_sensibilidad_relevancia.py`. ALS, el Two-Tower y
el híbrido conmutado (umbral 10, armado con esos mismos dos), semilla 42,
protocolo común, test con negativos muestreados, bajo tres definiciones de
relevancia: todas las interacciones de test (la de la tesis), solo nota ≥ 7 y
solo nota ≥ 8. Los candidatos y los negativos son idénticos en las tres
(parámetro nuevo `relevancia_minima` de `evaluate()`, que con `None` no cambia
nada): los libros de test con nota baja siguen en la lista pero no suman como
acierto. Control: la fila "todas" reproduce exactamente la semilla 42 de
`router_pareado_sampleado.csv` (diferencia 0.0000 en los tres modelos).

Nota ≥ 7: 64,5% de las interacciones de test (825 de 878 lectores con al menos
una); nota ≥ 8: 41,6% (766 lectores).

| Relevancia | NDCG@10 ALS / TT / híbrido | Recall@10 ALS / TT / híbrido | Hit@10 frío TT / híbrido | Hit@10 cálido ALS / TT |
|---|---|---|---|---|
| Todas | 0.5777 / 0.6097 / 0.6169 | 0.4503 / 0.5017 / 0.5009 | 0.1779 / 0.1377 | 0.3022 / 0.2663 |
| ≥ 7 | 0.5290 / 0.5507 / 0.5624 | 0.4694 / 0.5137 / 0.5166 | 0.2052 / 0.1583 | 0.3469 / 0.3008 |
| ≥ 8 | 0.4566 / 0.4676 / 0.4851 | 0.4755 / 0.5180 / 0.5231 | 0.2092 / 0.1620 | 0.3590 / 0.3114 |

Wilcoxon por lector (`sensibilidad_relevancia_pareado.csv`):

- **Two-Tower − ALS:** Recall@10 significativo en las tres (p < 0,001). NDCG@10
  solo con "todas" (+0.032, p = 0,0008); con ≥ 7, +0.022 (p = 0,33); con ≥ 8,
  +0.011 (p = 0,83).
- **Híbrido − ALS:** significativo en las dos métricas y las tres definiciones
  (NDCG@10 +0.039, +0.033 y +0.028; p < 0,001).
- **Híbrido − Two-Tower:** NDCG@10 no significativo con "todas" (p = 0,07, igual
  que en la tesis), significativo con ≥ 7 (+0.012, p = 0,009) y ≥ 8 (+0.018,
  p = 0,003). Recall@10 no significativo en ninguna.

**Lectura:**

1. El Two-Tower sigue metiendo en el top 10 más libros que al lector le
   gustaron (Recall@10), y su acierto en libros sin historial SUBE al exigir
   nota alta (0.178 → 0.205 → 0.209): los libros nuevos que recomienda
   tienden a ser los que después gustaron.
2. Su ventaja de NDCG@10 sobre ALS se achica y deja de ser significativa: mete
   más libros relevantes en el top 10, pero no los ordena mejor que ALS.
   Explicación probable, NO verificada: ALS usa la nota como confianza y el
   Two-Tower trata un 1 igual que un 10, así que puede ubicar libros leídos y
   mal puntuados por encima de los que gustaron. Para verificarlo habría que
   medir dónde quedan los libros de test con nota < 7 en cada modelo.
3. El híbrido conmutado es el más robusto: supera a ALS con cualquier
   definición y, con nota alta, también al Two-Tower. Refuerza la conclusión
   de la tesis (la combinación es la alternativa más robusta) y es coherente
   con la hipótesis, que dice que el Two-Tower "compite" en precisión global.
4. Es una sola semilla: sirve para la defensa, no para reemplazar la Tabla 4.4.

**Cambio en `src/evaluation/evaluator.py`:** parámetro opcional
`relevancia_minima` (por defecto `None`, sin efecto sobre ningún resultado
publicado). Filtra qué libros cuentan como acierto después de armar los
candidatos, sin tocar el generador aleatorio ni la lista.

## 2026-11-06 — ¿Cuántos libros nuevos son de autores que el lector ya leyó?

**Por qué:** en la revisión general de la tesis quedó abierta la pregunta
esperable del jurado: la ablación (4.6) dice que el *cold-start* sale del autor
y la editorial, pero ningún baseline usa el autor (el content-based solo usa el
resumen). ¿Una regla simple tipo "novedades de autores que el lector ya leyó"
alcanzaría al Two-Tower? Antes de correr nada, se midió cuánto margen tendría
esa regla.

**Cómo:** protocolo común (`cargar_datos`), autor y editorial de
`libros.parquet`. "Autor leído" = el lector tiene en el entrenamiento al menos
un libro de ese autor. Sin modelos, solo conteos.

| Partición | Libros | Interacciones | Autor conocido | Autor leído por el lector | Editorial leída por el lector |
|---|---|---|---|---|---|
| Test | sin historial | 4.249 | 65,6% | 26,3% | 64,1% |
| Test | con historial | 13.618 | 100% | 25,3% | 62,2% |
| Validación | sin historial | 7.304 | 63,8% | 23,7% | 56,6% |
| Validación | con historial | 23.531 | 100% | 21,4% | 52,2% |

**Lectura:**

- El 65,6% de "autor conocido" reproduce el número de la 4.4 (control).
- Una regla por autor solo puede acertar, en los libros nuevos, el 26,3% cuyo
  autor el lector ya leyó, pero ahí probablemente acierte mucho: con 100
  negativos al azar, casi ningún negativo comparte autor con el historial.
  El Two-Tower tiene 0.180 de acierto en ese segmento, así que el resultado de
  la comparación no es obvio.
- El argumento propio del Two-Tower estaría en el 39% restante de autores
  conocidos que el lector NO leyó (65,6% − 26,3%): ahí una regla no tiene
  señal y el Two-Tower puede transferir lo que aprendió de otros lectores.
- Propuesta a Matt (pendiente de su OK): (1) regla sin parámetros por autor,
  después editorial, después popularidad; (2) content-based con autor,
  editorial y género en el vector del libro, con pesos elegidos en
  validación; (3) separar el acierto frío en tres grupos: autor leído, autor
  conocido no leído, autor desconocido.

## 2026-11-06 — Experimento 36: regla por autor, content-based con atributos y su híbrido

**Por qué:** la entrada anterior. Matt dio el OK para medir las tres cosas
propuestas, y se sumó un control que surgió de los primeros números: si el
content-based con autor, editorial y género casi iguala al Two-Tower en libros
nuevos, ¿un híbrido conmutado ALS + ese content-based iguala al híbrido de la
tesis?

**Cómo** (`experimentos/36_autor_y_contenido.py`, 57 min):

- `src/models/content_based.py`: parámetro opcional `pesos_atributos`. Suma al
  vector de cada libro el one-hot de autor, editorial y género, cada bloque con
  la raíz de su peso; con el perfil "perfil", el puntaje suma, por atributo,
  peso × (suma de las notas que el lector dio a libros con ese valor). Con
  `None` (default) es exactamente el modelo publicado.
- `src/models/regla_atributos.py`: regla sin parámetros. Ordena por cantidad de
  libros del mismo autor que el lector puntuó en el entrenamiento (opcional:
  después editorial y género), después por el puntaje de Popularidad (m=2000)
  y desempata al azar por (semilla, lector).
- Validación (semillas 42, 1 y 2): pesos del content-based por barrido por
  coordenadas sobre 0 a 10.000; variante de la regla; umbral del híbrido ALS +
  content-based con atributos entre los mismos valores de la Tabla 3.5.
- Test: los ocho modelos sobre exactamente los mismos candidatos (cinco
  semillas) y catálogo completo con la semilla 42.
- Controles: ALS, el Two-Tower y el híbrido conmutado reproducen al último
  decimal `router_pareado_sampleado.csv` (exp. 10) en las cinco semillas y
  `catalogo_completo_por_modelo.csv` (exp. 31). Los grupos de autor reproducen
  la entrada anterior (26,3% / 39,3% / 34,4%). El barrido reproduce
  exactamente el NDCG de la clase real con los pesos elegidos.
- Primera corrida con la grilla hasta 100: el peso del autor quedó en el borde.
  Con la grilla hasta 10.000 el barrido elige lo mismo (autor 100, editorial 1,
  género 1), ahora dentro de la grilla.

**Validación (media de 3 semillas, NDCG@10):**

| Modelo | NDCG@10 | Hit frío | Hit cálido |
|---|---|---|---|
| Content-based (resumen) | 0.1725 | 0.0814 | 0.0951 |
| Content-based con atributos (autor 100, editorial 1, género 1) | 0.3374 | 0.1566 | 0.1695 |
| Popularidad | 0.4385 | 0 | 0.2451 |
| Regla (autor) — elegida | 0.4899 | 0.1144 | 0.2457 |
| Regla (autor + editorial) | 0.4385 | 0.1359 | 0.2139 |
| Regla (autor + editorial + género) | 0.4336 | 0.1397 | 0.2117 |
| Híbrido ALS + CB con atributos, umbral 0 — elegido | 0.4240 | 0.1255 | 0.2194 |
| Híbrido ALS + CB con atributos, umbral 10 | 0.4032 | 0.1161 | 0.2137 |

- El content-based con atributos mejora +0.165 sobre el de resumen, en las
  tres semillas (p < 1e-115). El género suma en el content-based (+0.012 en el
  barrido), a diferencia del Two-Tower, donde queda dentro del ruido.
- La regla supera al Two-Tower en validación (0.424, Tabla 3.5) por los 634
  lectores sin historial: la regla les da el orden de Popularidad y el
  Two-Tower, un orden al azar. En test hay solo 14.
- El híbrido con el content-based solo mejora a ALS con umbral 0: con umbral 10
  queda por debajo de ALS solo (0.4032 contra 0.4041). El del Two-Tower mejora
  hasta umbral 30 (Tabla 3.5): el Two-Tower ordena mejor que ALS también los
  libros con pocas interacciones; el content-based, solo los que no tienen
  ninguna.

**Test, negativos muestreados (media de 5 semillas):**

| Modelo | NDCG@10 | Recall@10 | Hit frío | Hit cálido |
|---|---|---|---|---|
| Híbrido conmutado (ALS + Two-Tower) | 0.6177 | 0.5043 | 0.1389 | 0.2795 |
| Híbrido ALS + CB con atributos | 0.6156 | 0.4986 | 0.1402 | 0.2759 |
| Two-Tower | 0.6149 | 0.5081 | 0.1800 | 0.2678 |
| ALS | 0.5756 | 0.4496 | 0.0017 | 0.3005 |
| Regla (autor) | 0.5598 | 0.4364 | 0.1413 | 0.2459 |
| Content-based con atributos | 0.4841 | 0.3703 | 0.1716 | 0.2040 |
| Popularidad | 0.4581 | 0.3298 | 0 | 0.2310 |
| Content-based (resumen) | 0.2017 | 0.1583 | 0.0720 | 0.1038 |

Wilcoxon por lector (NDCG@10):

- Regla < Two-Tower y Regla < ALS en las 5 semillas (p < 0,001); Regla >
  Popularidad (p < 1e-20). En la Tabla 4.1 quedaría quinta, entre EASE e
  item-kNN.
- Content-based con atributos < Two-Tower en las 5 (−0.13, p < 1e-34).
- Híbrido ALS + CB con atributos contra el híbrido de la tesis: −0.0021 de
  media, el de la tesis adelante en 4 de 5 semillas, ninguna significativa
  (p entre 0,11 y 0,67). Contra el Two-Tower: no significativo en ninguna.
- Hit frío total (bootstrap por lector, acierto medio de las 5 semillas):
  Two-Tower − Regla +0.039 [0.028; 0.052]; Two-Tower − CB con atributos
  +0.008 [−0.001; 0.018].

**Acierto por grupo de autor (test, muestreado, media de 5 semillas):**

| Libros | Grupo | ALS | Two-Tower | Híbrido ALS+TT | CB atributos | Híbrido ALS+CB | Regla |
|---|---|---|---|---|---|---|---|
| Sin historial | Autor leído (26%) | 0.000 | 0.456 | 0.368 | 0.537 | 0.450 | 0.537 |
| Sin historial | Autor conocido, no leído (39%) | 0.003 | 0.111 | 0.083 | 0.040 | 0.031 | 0.000 |
| Sin historial | Autor desconocido (34%) | 0.002 | 0.047 | 0.027 | 0.043 | 0.028 | 0.000 |
| Con historial | Autor leído | 0.406 | 0.382 | 0.380 | 0.631 | 0.372 | 0.630 |
| Con historial | Autor no leído | 0.265 | 0.229 | 0.246 | 0.059 | 0.243 | 0.116 |

IC 95% (bootstrap por lector): Two-Tower − CB con atributos: autor leído
−0.081 [−0.121; −0.048], conocido no leído +0.071 [0.051; 0.100], desconocido
+0.005 [−0.008; 0.018]. Híbrido ALS+TT − híbrido ALS+CB: autor leído −0.082
[−0.116; −0.055], conocido no leído +0.052 [0.036; 0.073], desconocido −0.001
(n.s.).

**Catálogo completo (semilla 42):** híbrido ALS + CB con atributos 0.0333,
content-based con atributos 0.0314, regla 0.0308, híbrido de la tesis 0.0297,
ALS 0.0260, Two-Tower 0.0251 (BPR-MF 0.0306 en el exp. 31). Híbrido ALS+CB
contra el de la tesis: +0.0036, p = 0,078; contra el Two-Tower: +0.0082,
p = 0,003. Regla contra Two-Tower y ALS: n.s. (p = 0,33 y 0,36).

**Lectura:**

1. La regla no alcanza al Two-Tower: le gana en lo obvio (novedades de autores
   que el lector ya lee) y no tiene nada en el 74% restante de los libros
   nuevos.
2. Un content-based con los mismos atributos que la torre del libro casi
   iguala al Two-Tower en libros nuevos (0.172 contra 0.180, n.s.), pero por
   otro camino: gana con los autores que el lector ya leyó y pierde con los
   que no leyó. La transferencia a autores no leídos (+0.071) es lo propio del
   Two-Tower: sale de lo que aprendió de otros lectores.
3. En precisión global el Two-Tower sigue siendo el mejor modelo individual;
   al content-based con atributos le falta la señal colaborativa en los libros
   con historial.
4. Los dos híbridos no se distinguen en test, en ningún protocolo. En
   validación el de la tesis queda arriba (0.4282 contra 0.4240), porque el
   Two-Tower también mejora a ALS en los libros con pocas interacciones.
5. Para la tesis: la segunda parte de la hipótesis ("los supera ampliamente
   en los libros sin historial") vale contra los 14 modelos de referencia,
   pero no contra un content-based con los mismos atributos. Coincide con lo
   que ya dice la 5.1 (la ventaja viene del autor y la editorial, no del
   resumen). Decisión de Matt pendiente: cómo incorporarlo al texto.

## 2026-11-06 (noche) — Decisión: el content-based con atributos reemplaza al de solo resumen

**Decisión de Matt** (después de ver el experimento 36):

- El *content-based* con autor, editorial y género (pesos 100, 1 y 1 respecto
  del resumen, elegidos en validación) **reemplaza** al *content-based* de solo
  resumen como modelo de referencia. Es aplicar el procedimiento de la 3.8: la
  variante que mejora en validación (+0.165 de NDCG@10, 3/3 semillas) se adopta.
- Quedan **fuera de la tesis** la regla por autor y el híbrido ALS +
  *content-based* con atributos. Sus resultados quedan registrados en la entrada
  anterior; sirven para la defensa (el híbrido empata con el de la tesis).
- SVD sale de la descripción del híbrido conmutado: el híbrido es ALS +
  Two-Tower y solo ordena. Su costo se re-midió sin SVD
  (`14_costo_computacional.py --modelos router`, `entrenar_svd=False`):
  297,5 s de entrenamiento, 172,7 ms de inferencia y 13.369.494 parámetros
  (Two-Tower + ALS). La diferencia de tiempos con la medición anterior
  (286,9 s y 156,1 ms) es ruido de medición.

**Cambios de código:**

- `src/config_final.py`: `content_based` con `pesos_atributos`.
- `src/models/hybrid.py`: `cb_pesos_atributos` (el híbrido ponderado de la
  3.7 usa el *content-based* de la configuración final).
- `src/models/router.py`: `entrenar_svd` (default True, como lo publicado).
- `experimentos/14`: `--modelos` (re-mide filas sueltas) y cuenta las sumas
  por atributo del *content-based* como parámetros.
- `experimentos/31`: `--sumar` agrega el *content-based* al catálogo completo
  sin re-entrenar los otros cinco modelos (BPR-MF varía entre corridas).
- `experimentos/36`: el *content-based* de solo resumen se pide explícito
  (`pesos_atributos=None`), así el experimento sigue reproduciéndose.
- `experimentos/38_ajuste_atributos_content_based.py`: el barrido de pesos por
  semilla, para la Tabla A.2 (que reporta la semilla 42).
- Resultados de la v8 archivados en `resultados/historico/v8_cb_resumen/`.

**Re-corridas** (`--modelos content_based` + `22_fusionar_parciales.py`): 01
(test y validación), 09, 31 `--sumar`, 14, 26 (híbrido ponderado), 28
(validación por lector), 16 (Figuras 4.1 y 4.3) y 38. Control: el
*content-based* nuevo da en test exactamente lo mismo que en el experimento 36
(NDCG@10 0.4841, *hit* frío 0.1716) y en validación 0.3374. El RMSE no cambia
(2.2388): la predicción de puntuaciones no usa los atributos.

**Resultados con el *content-based* nuevo (2026-11-07):**

| Medida | Antes (solo resumen) | Ahora (con atributos) |
|---|---|---|
| Test, NDCG@10 / Recall@10 (5 semillas) | 0.2017 / 0.1583 | 0.4841 / 0.3703 (9.º de 17) |
| Test, MAP@10 / MRR | 0.1367 / 0.3749 | 0.4354 / 0.6836 |
| Test, *hit* frío / cálido | 0.0720 / 0.1038 | 0.1716 / 0.2040 |
| RMSE | 2.2388 | 2.2388 (no cambia) |
| Validación, todos / con historial | 0.1725 / 0.2210 | 0.3374 (10.º) / 0.4807 (9.º) |
| Catálogo completo, NDCG@10 / Recall@10 | 0.0015 / 0.0013 | 0.0314 (1.º) / 0.0221 (3.º) |
| Catálogo completo, *hit* frío / cálido | — | 0.0162 (el mayor) / 0.0117 (igual al Two-Tower) |
| Cobertura / Gini / novedad / diversidad / serendipia | 0.0256 / 0.9939 / 17.33 / 0.3310 / 0.0017 | 0.0659 / 0.9684 / 14.92 / 0.5413 / 0.0259 (la mayor) |
| Costo: entrenamiento / inferencia / parámetros | 1,3 s / 49,3 ms / 914.580 | 9,5 s / 76,9 ms / 1.396.102 |

- Catálogo completo, Wilcoxon por lector del *content-based* contra ALS,
  Two-Tower, híbrido, BPR-MF y EASE: p = 0,31; 0,21; 0,90; 0,55 y 0,71. Con
  Holm sobre las 15 comparaciones de la Tabla 4.13 solo queda el híbrido sobre
  ALS (p ajustado 0,0074): el híbrido sigue siendo el único que supera a ALS
  en los dos protocolos.
- Híbrido ponderado (Tabla 3.6, validación, α: NDCG@10 / *hit* frío): 0,0:
  0.3368 / 0.1557; 0,3: 0.3868 / 0.0497; 0,5: 0.3987 / 0.0114; 0,7: 0.4104 /
  0.0114; 0,9: 0.4081 / 0.0114; 1,0: 0.4030 / 0.0114. Ahora la mejor mezcla
  supera levemente a ALS (antes empataba), pero queda debajo del híbrido
  conmutado (0.4282) y pierde los libros nuevos.
- Ajuste por semilla (experimento 38, Tabla A.2, semilla 42): 0.1705 →
  autor 300: 0.3133 → editorial 1: 0.3243 → género 1: 0.3366 → (2.ª pasada)
  autor 100: 0.3379. El barrido con la semilla 42 sola elige los mismos pesos.
- Puestos que se corren: BaselineOnly pasa al 12.º en test; la popularidad al
  10.º en test y en validación con historial; en catálogo completo, BPR-MF
  2.º, híbrido 3.º y Two-Tower 7.º.
- Consecuencia para el texto: la segunda parte de la hipótesis se verifica
  solo en parte (el Two-Tower sigue con el mayor acierto en libros nuevos en
  test, 0.1800, pero el *content-based* queda en 0.1716 y en validación y en
  catálogo completo lo iguala o lo supera levemente).
- `experimentos/26` y `28` evalúan con un envoltorio que saltea la predicción
  de puntuaciones (no la usan); las métricas no cambian.
- Documento de Matt con los cambios marcados: `tesis/entregas/Tesis de
  Maestría - con cambios.docx` (129 cambios con control de cambios, autor
  "Claude", más comentarios en las Figuras 4.1 y 4.3). La carpeta está en
  `.gitignore`.

## 2026-11-07 — Revisión de la implementación y del ajuste de SVD (experimento 39)

**Por qué:** pedido de Matt ("revisá la implementación del SVD bien"). Además,
en la Tabla A.3 el SVD final había quedado en el borde inferior de la grilla
en factores (20), épocas (20) y tasa de aprendizaje (0,005), y su RMSE es peor
que el de BaselineOnly, que es un caso particular de SVD.

**Resultados** (`experimentos/39_revision_svd.py`, validación, semilla 42,
`resultados/revision_svd.csv`):

1. Código correcto. `_estimar` (puntaje de ordenamiento) contra `estimate()`
   de surprise: diferencia máxima 1,8e-15. `predict_rating` contra la fórmula
   con recorte a 1-10 y desconocidos: 0. Fila `svd` contra el SVD interno de
   `cf_classic`: 0. El recorte afecta al 0,04% de las predicciones.
2. Ajuste: desde la configuración final, factores 1-10, épocas 3-15, tasa
   0,001-0,003 y regularización 0,3-0,5 empeoran todos (mejor vecino: 10
   factores o tasa 0,003, 1.8095 contra 1.8089). El óptimo es interior.
3. SVD contra BaselineOnly (RMSE de validación): BaselineOnly 1.7989; SVD sin
   factores, solo sesgos por SGD, 1.8118; SVD final 1.8089. Los factores
   aportan 0.003; la diferencia con BaselineOnly está en la estimación de los
   sesgos (SGD con la regularización común contra mínimos cuadrados
   alternados con regularización propia).
4. Hipótesis descartada: que el SGD sobreajustara los sesgos de los libros
   con una sola puntuación. |b_i| medio con 1 puntuación: SVD 0.123,
   BaselineOnly 0.119; con más de 20: 0.481 y 0.465.

**Propuesta a Matt (pendiente):** sumar a la Tabla A.3 los valores del lado
inferior (10 factores, 15 épocas, tasa 0,003) y una oración en el Anexo A
sobre por qué SVD no supera a BaselineOnly.

## 2026-11-08 — Experimento 40: pruebas para mejorar el Two-Tower

**Por qué:** Matt: "probaría cosas para mejorar al Two-Tower; a los otros ya
los dejaría así". Dos ideas que salen de la tesis: la fidelidad al autor
(experimento 36: el content-based con atributos le gana al Two-Tower en los
autores que el lector ya leyó) y la nota en el entrenamiento (5.5: el
Two-Tower trata un 1 como un 10).

**Cambios en `src/models/two_tower.py`** (opcionales; con los defaults, el
modelo publicado no cambia):

- `perfil_lector`: la torre del lector suma a su identificador una proyección
  del promedio, ponderado por la nota, de los vectores de los autores (y
  editoriales) que leyó, con sus 64 valores de más peso (`PerfilUserTower`).
- `peso_nota`: peso de cada ejemplo de entrenamiento según la nota ("lineal" =
  nota / media; "cuadratico" = (nota / media)²; "umbral" = 1 si es 7 o más,
  0,5 si no). keras_rs espera un peso por elemento de la lista: se repite el
  de la fila.

**Procedimiento:** validación, semillas 42, 1 y 2, contra la configuración
vigente y sobre los mismos candidatos; también el híbrido conmutado con cada
variante. El generador global de Keras se reinicia antes de cada
entrenamiento, así que cada Two-Tower es "el primero del proceso".

| Variante | Two-Tower NDCG@10 | dif | mejora | p<0,05 | Híbrido dif |
|---|---|---|---|---|---|
| Vigente | 0.4243 | — | — | — | — |
| Perfil de autor | 0.4241 | −0.0003 | 1/3 | 1/3 | −0.0016 |
| Perfil de autor y editorial | 0.4226 | −0.0018 | 1/3 | 0/3 | −0.0011 |
| Peso por nota, lineal | 0.4276 | +0.0032 | 3/3 | 3/3 | +0.0009 |
| Peso por nota, umbral 7 | 0.4270 | +0.0026 | 3/3 | 3/3 | +0.0006 |

**Lectura:**

- El perfil de autores no ayuda. El Two-Tower ya transfiere el autor por la
  torre del libro; sumarlo del lado del lector no agrega señal.
- Ponderar por la nota mejora al Two-Tower en las tres semillas, con p < 0,05
  por lector en las tres. La lineal supera el criterio de la 3.8 por muy poco
  (+0.0032 contra 0.003). Tiene sentido: el NDCG@10 pondera por la nota.
- Casi no mueve al híbrido (+0.0009): ahí el Two-Tower ordena solo los libros
  con hasta 10 interacciones, y la mejora está en los libros con historial.
- Siguiente paso (experimento 41): ponderación cuadrática y un híbrido
  "mixto" (Two-Tower solo en los libros nuevos y promedio de percentiles en
  el resto).

## 2026-11-08 — Experimento 41: híbrido "mixto" y ponderación cuadrática

**Idea:** en la Tabla 4.11 la fusión de percentiles tiene el mayor acierto en
los libros con historial, y la conmutación es la que conserva los libros
nuevos. `RouterRecommender(modo="mixto")` junta las dos: Two-Tower solo en los
libros con hasta `umbral` interacciones y, en el resto, `peso_cf` · ALS +
(1 − `peso_cf`) · Two-Tower en percentiles. Además, ponderación cuadrática de
la nota en el Two-Tower.

**Resultados** (validación, 3 semillas, diferencia contra el híbrido vigente
0.4286; `resultados/mejoras_hibrido.csv`):

| Modelo | NDCG@10 | dif | mejora | p<0,05 |
|---|---|---|---|---|
| Two-Tower vigente / lineal / cuadrático | 0.4243 / 0.4276 / 0.4290 | | | |
| Conmutado u10 + TT lineal | 0.4295 | +0.0009 | 3/3 | 1/3 |
| Mixto u10, ALS 0,7 + TT vigente | 0.4335 | +0.0049 | 3/3 | 3/3 |
| Mixto u0, ALS 0,5 + TT vigente | 0.4347 | +0.0061 | 3/3 | 2/3 |
| Mixto u0, ALS 0,5 + TT lineal | 0.4359 | +0.0073 | 3/3 | 3/3 |
| Mixto u0, ALS 0,5 + TT cuadrático | 0.4358 | +0.0072 | 3/3 | 3/3 |
| Mixto u10, ALS 0,7 + TT cuadrático | 0.4353 | +0.0067 | 3/3 | 3/3 |

- Two-Tower con ponderación cuadrática contra el vigente: +0.0040, +0.0050 y
  +0.0049 por semilla (cumple la 3.8 con holgura; la lineal, +0.0028 a
  +0.0035).
- El híbrido mixto mejora al conmutado en todas las semillas, con cualquier
  Two-Tower. La mejora sale de los libros con historial: promediar ALS y el
  Two-Tower ahí mejora sobre ALS solo, y los libros nuevos siguen en el
  Two-Tower.
- Los mejores valores quedaron en el borde de lo probado (umbral 0, peso de
  ALS 0,7, exponente 2): experimento 42 con la grilla ampliada.

## 2026-11-08 — Experimento 42: exponente de la nota y grilla del híbrido mixto

**Por qué:** el experimento 41 dejó las mejores opciones en el borde de lo
probado. Acá se amplía: exponentes 2, 3 y 4 de la nota en el Two-Tower
(normalizados a media 1) y la grilla umbral {0, 5, 10, 20} × peso de ALS
{0,5; 0,6; 0,7; 0,8} del híbrido mixto, con cada Two-Tower. Validación,
semillas 42, 1 y 2, mismos candidatos para todos y el generador de Keras
reiniciado antes de cada entrenamiento
(`resultados/ajuste_peso_nota_y_mixto.csv` y `_por_lector.parquet`).

**Reproducibilidad:** las filas que comparte con el experimento 41 (ALS, el
Two-Tower vigente, el cuadrático y los híbridos u10/0,7 y u0/0,5 con el
cuadrático) dan idénticas en todos los decimales.

**Two-Tower** (diferencia contra el vigente; las tres semillas mejoran y son
significativas por lector en las tres):

| Variante | NDCG@10 | dif | dif contra nota² por semilla | Hit frío | Hit cálido |
|---|---|---|---|---|---|
| Vigente (sin ponderar) | 0.4243 | — | | 0.1565 | 0.2123 |
| nota² | 0.4290 | +0.0047 | — | 0.1538 | 0.2144 |
| nota³ | 0.4301 | +0.0058 | +0.0025, +0.0004, +0.0004 | 0.1535 | 0.2148 |
| nota⁴ | 0.4309 | +0.0065 | +0.0024, +0.0016, +0.0016 | 0.1524 | 0.2150 |

- Las potencias 3 y 4 no superan a la cuadrática por más del margen de la 3.8
  (+0.0011 y +0.0019): se mantiene la cuadrática.
- El desvío entre semillas del Two-Tower vigente es 0.0028, del orden del
  margen de ruido.
- Cuanto más pesa la nota, algo menos de acierto en libros sin historial y algo
  más en libros con historial.

**Híbrido mixto con el Two-Tower cuadrático** (NDCG@10; referencia: conmutado
u10 con el mismo Two-Tower, 0.4294, del experimento 41; el conmutado vigente
con el Two-Tower vigente da 0.4286):

| Umbral \ peso de ALS | 0,5 | 0,6 | 0,7 | 0,8 |
|---|---|---|---|---|
| 0 | 0.4358 | 0.4362 | 0.4364 | 0.4349 |
| 5 | 0.4348 | 0.4351 | 0.4354 | 0.4347 |
| 10 | 0.4342 | 0.4347 | 0.4353 | 0.4349 |
| 20 | 0.4348 | 0.4354 | 0.4360 | 0.4354 |

- Las 16 combinaciones mejoran al conmutado en las tres semillas (+0.0048 a
  +0.0070) y están todas a menos de 0.003 de la mejor: la grilla es plana.
- El acierto en libros sin historial baja al subir el umbral o el peso de ALS:
  0.1549 con umbral 0 y peso 0,5 (el más alto de la grilla) contra 0.1386 con
  umbral 20 y peso 0,8. El conmutado vigente tiene 0.1230.
- Con nota⁴ el mejor híbrido llega a 0.4384, pero la diferencia contra el
  mismo híbrido con nota² (0.4358) también queda dentro del margen.

**Propuesta (pendiente del control en catálogo completo, experimento 43, y de
Matt):**

- Two-Tower: `peso_nota=2.0`. Es la mejor variante de la primera prueba
  (experimento 41, +0.0047, 3/3) y la segunda prueba no la mejora por más del
  margen.
- Híbrido: `modo="mixto"`, `umbral=0`, `peso_cf=0.5`. El Two-Tower ordena solo
  los libros sin interacciones y, en el resto, se promedian por igual los
  percentiles de ALS y del Two-Tower. Es la mejor variante de la primera prueba
  (experimento 41, +0.0064 contra el conmutado con el mismo Two-Tower, 3/3), la
  grilla no la mejora por más del margen, no tiene parámetros afinados (umbral
  mínimo y pesos iguales) y es la de mayor acierto en libros nuevos.

## 2026-11-08 — Experimento 43: control en catálogo completo y decisión

**Por qué:** los experimentos 40 a 42 eligen con negativos muestreados (el
protocolo de la 3.8), pero la tesis sostiene que el híbrido supera a ALS en los
dos protocolos (4.8). Con 48.868 candidatos, los libros sin historial que el
híbrido le deja al Two-Tower compiten contra todo el catálogo. Antes de
adoptar, se mide en catálogo completo sobre validación (test no se toca),
semilla 42 (`resultados/catalogo_completo_candidatos.csv` y
`_por_lector.parquet`). Las combinaciones se arman con la misma fórmula que
`RouterRecommender`; verificado idéntico a la clase en 25 lectores para seis
híbridos.

| Modelo | NDCG@10 | Recall@10 | Hit frío | Hit cálido | Cobertura | p contra el híbrido vigente |
|---|---|---|---|---|---|---|
| ALS | 0.0272 | 0.0174 | 0.0000 | 0.0179 | 1,1% | 0,003 |
| Two-Tower vigente | 0.0253 | 0.0166 | 0.0115 | 0.0136 | 4,7% | 0,014 |
| Two-Tower nota² | 0.0270 | 0.0173 | 0.0126 | 0.0142 | 4,4% | 0,25 |
| Híbrido vigente (conmutado u10 + TT vigente) | 0.0303 | 0.0198 | 0.0089 | 0.0167 | 1,7% | — |
| Conmutado u10 + TT nota² | 0.0306 | 0.0204 | 0.0100 | 0.0167 | 1,7% | 0,98 |
| **Mixto u0, pesos iguales + TT nota²** | **0.0323** | 0.0194 | **0.0207** | 0.0150 | 2,6% | 0,021 |
| Mixto u0, ALS 0,8 + TT nota² (el mayor) | 0.0329 | 0.0206 | 0.0186 | 0.0162 | 2,4% | 0,0008 |

- La ponderación por la nota también mejora al Two-Tower en catálogo completo
  (0.0253 a 0.0270), donde queda empatado con ALS (p = 0,997).
- Las cuatro variantes con umbral 0 son las mejores de la grilla también en
  este protocolo (0.0323 a 0.0329); con umbrales mayores el híbrido baja.
- El híbrido propuesto supera al vigente (p = 0,021) y a ALS (p = 0,002), y
  más que duplica su acierto en libros nuevos, a cambio de algo de acierto en
  libros con historial.

**Validación por lector del híbrido propuesto** (Wilcoxon, experimento 42,
semillas 42, 1 y 2):

- Contra el híbrido vigente: +0.0087, +0.0060 y +0.0069 (p < 0,005 en las tres).
- Contra el Two-Tower nota²: +0.0049, +0.0069 y +0.0085 (p < 10⁻⁵ en las tres).
  Con el híbrido anterior, la tesis decía que no superaba al Two-Tower de forma
  significativa.
- Contra las otras combinaciones de la grilla (u0 con ALS 0,7; u10 con ALS
  0,7): diferencias de ±0.001, p > 0,07.

**Decisión** (2026-11-08, con el pedido de Matt de mejorar el Two-Tower y el
híbrido aunque haya que re-correr todo):

- Two-Tower: `peso_nota=2.0`.
- Híbrido: `modo="mixto"`, `umbral=0`, `peso_cf=0.5`.
- Criterio: la regla de la 3.8 aplicada en secuencia. En la primera prueba
  (experimento 41) ganan la ponderación cuadrática y el híbrido u0 con pesos
  iguales; la segunda (experimento 42) no los mejora por más del margen; y el
  catálogo completo no contradice la elección.
- La configuración anterior queda como `CONFIG_VARIANTE=v9_tt_sin_ponderar` y
  sus resultados en `resultados/historico/v9_tt_sin_ponderar/`.

**Cambios de código para la re-corrida:**

- `TwoTowerRecommender.fit` reinicia el generador global de Keras: cada
  entrenamiento es reproducible e independiente del orden. El comentario viejo
  atribuía la variación a los hilos; era el generador.
- Caché opcional de entrenamientos del Two-Tower (`TT_CACHE_DIR`). La clave
  cubre los parámetros, la semilla, las filas de entrenamiento y el contenido
  cargado, y lo cargado es idéntico a reentrenar. No se usa en el 04 ni en
  el 14.
- `config_final.crear_hibrido(cf, tt, seed, **overrides)`: los experimentos
  construyen el híbrido desde la config final, no con `umbral=10` escrito a
  mano (10, 11, 12, 13, 15, 31, 35 y 36).
- Experimento 10: controles de fusión (mismo peso) y de conmutación pura (mismo
  umbral). Experimento 11: grilla umbral × peso de ALS (Tabla 3.5).
  Experimento 31: `--actualizar` (solo el Two-Tower y el híbrido; BPR-MF queda
  como está). 16, 32 y 34 adaptados a las salidas nuevas.

## 2026-11-09 — Re-corrida v10: Two-Tower con la nota² e híbrido nuevo

**Qué:** todo lo que depende del Two-Tower o del híbrido, con la configuración
adoptada el 2026-11-08 (experimentos 01 test y validación, 02, 04, 09, 10, 11,
12, 13, 14, 15, 22, 28, 29, 31 `--actualizar`, 33, 35 y 36; después 16, 32 y
34). Sin fallos. Los resultados anteriores quedan en
`resultados/historico/v9_tt_sin_ponderar/`.

**Orden y tiempos** (en CPU, unas 9 h 40 en total). Con el caché del Two-Tower
(`TT_CACHE_DIR`), salvo en el 04, que entrena Neural CF después del Two-Tower en
el mismo proceso, y en el 14, que mide tiempos:

| Paso | Experimentos | Tiempo |
|---|---|---|
| 1 | 01 test y 01 `--split validation --seeds 3`, los dos con `--modelos two_tower_regression two_tower router` | 51 y 50 min |
| 2 | 09 con los mismos `--modelos`; 22 | 62 min; segundos |
| 3 | 10; 02 | 39 y 50 min |
| 4 | 15; 13; 31 `--actualizar`; 28; 11 | 11, 6, 3, 30 y 8 min |
| 5 | 29 desde cero (se borran `ablacion_two_tower.csv` y su `_por_lector.npz`, que si no retoma); 29 `--resumen` | 2 h 33; segundos |
| 6 | 33; 12; 35 | 14, 28 y 12 min |
| 7 | 04; 14 `--modelos two_tower_regression two_tower router`, sin caché | 15 y 11 min |
| 8 | 16; 32; 34 | segundos |
| 9 | 36 | 34 min |

**Controles:**

- Validación: el Two-Tower da 0.4290 y el híbrido 0.4358, idénticos a los del
  experimento 42. Cada entrenamiento del Two-Tower es reproducible bit a bit.
- Las filas de Neural CF de la calibración (experimento 04) salen idénticas.
- El experimento 33 reproduce exactamente las semillas de la ablación (29):
  la Tabla 4.10 ya no necesita aclarar que difiere de la 4.9.
- Los controles internos de 35 (contra el 10) y de 36 (contra el 10 y el 31)
  dan diferencia 0.

**Test, negativos muestreados (cinco semillas):**

| Modelo | NDCG@10 | Recall@10 | Hit frío | Hit cálido |
|---|---|---|---|---|
| Two-Tower (antes → ahora) | 0.6149 → 0.6249 | 0.5081 → 0.5121 | 0.1800 → 0.1764 | 0.2678 → 0.2710 |
| Híbrido (antes → ahora) | 0.6179 → 0.6389 | 0.5067 → 0.5204 | 0.1382 → 0.1785 | 0.2792 → 0.2757 |
| Fusión de percentiles | 0.5908 | 0.4661 | 0.0017 | 0.3076 |
| Conmutación pura (umbral 0) | 0.6149 | 0.4973 | 0.1374 | 0.2779 |

- El híbrido es el mejor en NDCG@10, Recall@10, MAP@10, MRR y hit frío.
- Híbrido contra el Two-Tower: significativo en las cinco semillas en NDCG@10
  (IC 95% de la semilla 42: 0.011 a 0.024) y en cuatro en Recall@10. Antes no
  lo era en ninguna.
- Híbrido contra la fusión y contra la conmutación pura: significativo en las
  cinco semillas.
- Two-Tower contra ALS (diez semillas): de 0.042 a 0.054 en NDCG@10, p < 0,001
  en todas; IC 0.029 a 0.056.

**Catálogo completo (semilla 42):**

- Híbrido 0.0393 (primero; antes 0.0295, tercero), content-based 0.0314,
  BPR-MF 0.0306, EASE 0.0290, Two-Tower 0.0265 (quinto; antes 0.0251,
  séptimo), ALS 0.0260.
- El híbrido supera a los otros cinco de la Tabla 4.13: p < 0,001 contra ALS
  y el Two-Tower, 0,003 contra EASE, 0,011 contra el content-based y 0,029
  contra BPR-MF. Con Holm siguen significativas las tres primeras.
- ALS y el Two-Tower siguen empatados (p = 0,80).
- Mecanismo: en los libros con historial el híbrido promedia dos percentiles,
  que solo llegan arriba si los dos modelos coinciden, así que los libros
  nuevos que el Two-Tower ubica primero llegan con más facilidad al top 10.
  Ocupan el 10,9% de sus listas, contra el 4,2% en las del Two-Tower, y el hit
  frío se duplica (0.0144 → 0.0287). Con negativos muestreados el efecto es
  leve (0.1764 → 0.1785).

**Otros cambios:**

- Ablación (Tabla 4.9): sin contenido −0.052. La editorial pasa a ser
  significativa en 2 de 3 semillas (−0.0045); el resumen y el género siguen
  dentro del ruido.
- Autor (Tabla 4.10): los libros nuevos de autor conocido caen un 39,9% sin
  el autor (antes 41,6%).
- Robustez 2024: el híbrido supera al Two-Tower en las tres semillas (antes
  en una).
- Relevancia ≥ 7 (experimento 35): el Two-Tower ahora supera a ALS en NDCG@10
  con p = 0,0004 (antes p = 0,33). La ponderación resuelve la limitación de la
  5.5.
- Calibración del Two-Tower: afín 2.38 (antes 2.31). La isotónica empeora a
  2.87 (antes 2.33).
- Costo: Two-Tower 291 s y 34 ms por lector; híbrido 289 s y 157 ms.
- Composición: el híbrido duplica la cobertura de ALS (2,2% contra 1,0%) y
  pasa a ser el primero en serendipia.

- Experimento 36 (autor y content-based), re-corrido con el Two-Tower nuevo,
  con controles exactos contra el 10 y el 31.
  - En las novedades de autores conocidos que el lector no leyó, el Two-Tower
    acierta 2,6 veces más que el content-based: 0.105 contra 0.040 (antes
    2,8).
  - En las de autores que ya leyó gana el content-based: 0.537 contra 0.449.
  - En la 5.2, "casi tres veces más" pasa a "más del doble".
- Pruebas: pasan las 48. La variante `previa` fallaba desde el content-based
  con atributos, porque no sacaba los pesos de atributos. Ahora reproduce la
  config v7 completa.

**Documento:** `tesis/entregas/Tesis de Maestría - v10 con cambios.docx`, con
cambios marcados sobre la base aceptada. Incluye las correcciones de la
verificación de números (`tesis/entregas/verificacion_numeros.md`, no se versiona).

## 2026-11-09 — Revisión del repositorio antes del commit

**Privacidad:**

- Cuatro nombres de usuario reales seguían en archivos versionados: los tres
  casos del análisis cualitativo (`notebooks/analisis_cualitativo.py`, su
  salida `analisis_cualitativo_resultados.txt` y su resumen en esta bitácora)
  y el caso de *overlap* train/test de la revisión de datos. Se reemplazaron
  por sus seudónimos (L3531, L2165, L9788 y L4704), verificados contra los
  datos: 2.262, 0 y 15 interacciones en train, y el par con `frankenstein-1`.
  Con los datos seudonimizados, el script vuelve a encontrar a sus lectores.
- El barrido de la "Revisión de integridad de datos y reproducibilidad"
  (2026-09-21, hallazgo 5) no los había detectado. Siguen en el historial de
  git desde el primer commit (`509d004`). El repositorio es privado; antes de
  hacerlo público, hay que reescribir el historial o publicar desde un
  repositorio limpio.
- Barrido nuevo: cada palabra de 5 o más caracteres de los archivos que se
  versionan contra los 12.563 nombres del mapa, y cada columna de texto de
  los CSV, parquet y npz. Quedan solo palabras comunes que coinciden con algún
  nombre ("cualquier", "bloque", "lecturas", títulos de libros) e `id_libro`
  numéricos que coinciden con nombres numéricos. Ningún `id_lector`
  versionado es un nombre real.

**Código:**

- pyflakes no da avisos en todo el código que se versiona: se sacaron dos
  imports y una variable sin uso, y cuatro f-strings sin variables del
  scraping. Pasan las 48 pruebas.
- `environment.yml` no correspondía al entorno de los resultados: pedía jax,
  cuando Keras corre sobre torch por la variable `KERAS_BACKEND=torch` del
  usuario, y le faltaban torch, keras-rs, scipy, matplotlib y python-docx.
  Ahora fija las versiones que produjeron los resultados y define
  `KERAS_BACKEND`. El README activaba un entorno con otro nombre.
- README al día: experimentos 25 a 43, 48 pruebas, 17 modelos, el híbrido
  nuevo y la reproducibilidad (el Two-Tower ya es reproducible bit a bit;
  BPR-MF varía por los hilos).
- Docstrings: el del router describía la conmutación pura como si fuera la
  configuración final, y el del experimento 25 nombraba la Figura 3.1.
- `configs/runs/two_tower_final.yaml` no reproducía el Two-Tower final: fijaba
  5 épocas (la configuración final tiene 10). El de regresión partía del
  Two-Tower de *ranking*, así que heredaba `peso_nota=2.0` y 8 negativos, y
  fijaba `l2` 0,001 (el final tiene 0). Los dos pasan a tomar todo de
  `src/config_final.py`, como `router_final.yaml`. Ningún resultado sale de
  estos yaml: los experimentos usan `crear_modelo`.
- `tesis/rasterizar.py` usa un perfil temporal de Edge y falla si el PNG no se
  reescribe. Con el perfil por defecto, Edge podía terminar sin error y sin
  escribir el PNG (pasó con las figuras de la v10, que se rasterizaron con un
  perfil temporal).
- `src/data/preprocessing.py`, `splitting.py` y `anonimizar.py` ignoraban las
  opciones que no conocían: `python -m src.data.splitting --help` regeneró
  los cuatro splits base. Quedaron idénticos (las mismas filas, lectores y
  libros que `estadisticas_dataset.csv`, seudonimizados, y `--comunes
  --verificar` coincide en los cuatro), pero `preprocessing` habría
  sobreescrito `data/processed/` con los nombres sin seudonimizar. Ahora usan
  argparse: `--help` muestra el uso y una opción desconocida corta antes de
  escribir.

**Fuera del repositorio** (pasan a `tesis/entregas/`, que no se versiona):
`informes/redaccion_v10.md` (borrador superado), `informes/revision_cap5.md`
(sus 20 párrafos están textuales en el borrador) e
`informes/verificacion_numeros.md` (verificación del documento de Word).

**Queda como estaba:** `tesis/borrador.md`, con los números anteriores a la
v10 (lo dice su nota inicial).

**Organización para la entrega** (Matt: que la estructura se entienda a simple
vista):

- README: arriba, «Cómo leer este repositorio», con la estructura (suma
  `resultados/` y `configs/`), el mapa de cada tabla y figura de la tesis a
  su experimento y su CSV, y los nombres que el código y los CSV conservan de
  antes de la redacción ("CF clasico" y "ROUTER" son ALS y el híbrido
  conmutado). Además, el orden entre los experimentos que leen la salida de
  otro, la fila del 32 (Tablas 4.5 a 4.16, no 4.4 a 4.11) y las del 02 y el
  15 sin "H1" ni "router".
- `informes/pruebas_two_tower.md` y `tuning_baselines.md` (experimentos 23 y
  24) se compilaron el 2026-11-06 y quedaron superados: el primero describe
  el híbrido de conmutación pura y no tiene las pruebas 40 a 43, y el segundo
  da el *content-based* de solo resumen. Salen del repositorio con sus dos
  scripts: lo vigente son los Anexos A y B del experimento 34, que lee los
  mismos CSV.
- También sale `tesis_recsys_planificacion.md`, el plan de trabajo de julio,
  con las hipótesis H1 a H4, que la tesis ya no usa. Las entradas que lo
  citan quedan como estaban, y el encabezado de la bitácora avisa que ya no
  está. El docstring del 34, el de `notebooks/validacion_criticas_h4.py` y la
  primera celda de `notebooks/03_eda.ipynb` dejan de nombrar estos archivos.
- Además salen:
  - `informes/tablas_y_graficos.md`, la hoja de septiembre editada a mano,
    con 9 modelos y los números de entonces. Lo vigente está en
    `tablas_capitulo_4.md`, `tablas_anexos.md` y la tesis. El comentario de
    `16_graficos.py` que la nombraba ahora dice para qué son los SVG sueltos.
  - `notebooks/criticas_sentimiento_sample.csv`, que pasa al `.gitignore`:
    guarda el texto completo de 5.000 críticas del sitio y nada lo lee. Su
    resultado está en la entrada del 2026-08-31, y
    `notebooks/validacion_criticas_h4.py` lo regenera desde `data.db`.
  - `resultados/ndcg_por_usuario_{cf,tt}.npy` y
    `resultados/curva_cruce_{cf,tt}.parquet`, de corridas sueltas de
    septiembre: ningún script los escribe ni los lee, y ningún commit tuvo el
    código que los generó.
  - `informes/figuras/lector.png`, de octubre, que no estaba versionado: no es
    una figura de la tesis, y nada lo genera ni lo usa.
- `resultados/historico/v8_cb_resumen/` y `v9_tt_sin_ponderar/` eran copias
  completas de los resultados. Quedan solo los archivos que cambiaron en la
  versión siguiente: 11 de 68 en la v8 y 40 de 98 en la v9, sin contar los
  `LEEME.md`. Los demás eran idénticos a los de la versión siguiente (57 de
  la v8 contra la copia de la v9 y 53 de la v9 contra lo vigente), más las
  copias de los archivos que salieron sin reemplazo (los cuatro de septiembre
  y `lector.png`). `v7/` no se recorta: la usan un test y el experimento 21.
- Esta bitácora: un encabezado que dice dónde están los resultados finales
  y qué archivos citados ya no están, el orden y los tiempos de la re-corrida
  v10, y dos enlaces rotos (el scraping de críticas y el script de semillas
  que hoy es el experimento 02).
- `resultados/historico/LEEME.md`: qué versión guarda cada carpeta y qué la
  reemplazó.
